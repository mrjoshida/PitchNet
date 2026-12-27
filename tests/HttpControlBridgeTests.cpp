#include "../Source/Audio/BreathSibilanceDetector.h"
#include "../Source/IPC/HttpControlBridge.h"
#include "../Source/IPC/httplib.h"
#include "../Source/Models/Project.h"
#include "../Source/Undo/PitchUndoManager.h"
#include "../Source/Utils/Constants.h"
#include "../Source/Utils/PitchCurveProcessor.h"
#include "TestAssert.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace
{

constexpr int kNoteFrames = 40;
constexpr int kNumNotes = 4;

void populateTestProject(Project& project, const std::vector<float>& midiNotes, double timelineOffsetSec = 0.0)
{
    project.clearNotes();
    project.setProjectKey(7, ScaleMode::Major); // G major
    project.setScaleMode(ScaleMode::Major);
    project.setTimelineTempoBpm(124.0);

    const int n = static_cast<int>(midiNotes.size());
    const int totalFrames = n * kNoteFrames;
    for (int i = 0; i < n; ++i)
    {
        Note note(i * kNoteFrames, (i + 1) * kNoteFrames, midiNotes[static_cast<size_t>(i)]);
        note.setOriginalDeltaPitch(std::vector<float>(kNoteFrames, 0.0f));
        note.setDeltaPitch(note.getOriginalDeltaPitch());
        project.addNote(note);
    }

    auto& audio = project.getAudioData();
    audio.sampleRate = SAMPLE_RATE;
    audio.timelineOffsetSeconds = timelineOffsetSec;
    audio.melSpectrogram.assign(static_cast<size_t>(totalFrames), std::vector<float>(1, 0.0f));
    audio.voicedMask.assign(static_cast<size_t>(totalFrames), true);
    audio.breathSibilance.assign(static_cast<size_t>(totalFrames), breathsibilance::None);
    if (n >= 4)
    {
        for (int f = 3 * kNoteFrames; f < 4 * kNoteFrames; ++f)
            audio.breathSibilance[static_cast<size_t>(f)] = breathsibilance::Breath;
    }

    audio.denseF0.resize(static_cast<size_t>(totalFrames));
    for (int i = 0; i < totalFrames; ++i)
        audio.denseF0[static_cast<size_t>(i)] =
            midiToFreq(midiNotes[static_cast<size_t>(i / kNoteFrames)]);
    audio.f0 = audio.denseF0;
    audio.waveform.setSize(1, totalFrames * HOP_SIZE);
    for (int i = 0; i < audio.waveform.getNumSamples(); ++i)
        audio.waveform.setSample(0, i, 0.25f);
    audio.originalWaveform.makeCopyOf(audio.waveform);
    PitchCurveProcessor::rebuildCurvesFromSource(project, audio.denseF0);
}

class MockBridgeHost final : public pitchnet::ipc::IpcBridgeHost
{
public:
    MockBridgeHost(juce::String track, double sr = 48000.0)
        : trackName(std::move(track)), sampleRate(sr)
    {
    }

    juce::String getTrackName() const override { return trackName; }
    juce::String getPluginFormat() const override { return "VST3"; }
    double getSampleRate() const override { return sampleRate; }
    double getBpm() const override { return bpm; }
    double getPlayheadSec() const override { return playheadSec; }
    int getRegionCount() const override { return project ? 1 : 0; }
    double getTimelineOffsetSeconds() const override { return timelineOffsetSec; }
    bool isInteractiveDragActive() const override { return dragActive; }

    Project* getActiveProject() override { return project.get(); }
    PitchUndoManager* getActiveUndoManager() override { return &undoManager; }

    void onProjectEdited(Project&, bool noteListChanged, bool needsResynthesis) override
    {
        ++editNotifications;
        lastNoteListChanged = noteListChanged;
        lastNeedsResynth = needsResynthesis;
    }

    pitchnet::ipc::CaptureRegionResult triggerCaptureRegion(juce::int64 startSample,
                                                            juce::int64 endSample) override
    {
        lastCaptureStart = startSample;
        lastCaptureEnd = endSample;
        ++captureTriggerCount;
        return {true, "reanalysis_triggered", {}};
    }

    juce::String trackName;
    double sampleRate = 48000.0;
    double bpm = 124.0;
    double playheadSec = 2.5;
    double timelineOffsetSec = 0.0;
    bool dragActive = false;
    std::unique_ptr<Project> project;
    PitchUndoManager undoManager{100};
    int editNotifications = 0;
    bool lastNoteListChanged = false;
    bool lastNeedsResynth = false;
    int captureTriggerCount = 0;
    juce::int64 lastCaptureStart = -1;
    juce::int64 lastCaptureEnd = -1;
};

juce::var parseJsonOrFail(const std::string& body)
{
    juce::var out;
    auto res = juce::JSON::parse(juce::String::fromUTF8(body.data(), static_cast<int>(body.size())), out);
    CHECK(res.wasOk());
    return out;
}

void invokeOnMessageThread(std::function<void()> fn)
{
    std::mutex m;
    std::condition_variable cv;
    bool done = false;
    juce::MessageManager::callAsync([&]() {
        fn();
        {
            std::lock_guard<std::mutex> lk(m);
            done = true;
        }
        cv.notify_one();
    });
    std::unique_lock<std::mutex> lk(m);
    cv.wait(lk, [&]() { return done; });
}

void runServeFixtureMode(const juce::File& instancesDir)
{
    MockBridgeHost leadHost("Lead Vox", 48000.0);
    leadHost.project = std::make_unique<Project>();
    populateTestProject(*leadHost.project, {67.22f, 69.15f, 71.0f, 72.0f});

    MockBridgeHost harmHost("Harmony High", 48000.0);
    harmHost.project = std::make_unique<Project>();
    populateTestProject(*harmHost.project, {67.49f, 68.51f, 71.0f, 72.0f});

    MockBridgeHost breathHost("Breath Only", 48000.0);
    breathHost.project = std::make_unique<Project>();
    populateTestProject(*breathHost.project, {60.0f, 62.0f});
    {
        auto& labels = breathHost.project->getAudioData().breathSibilance;
        std::fill(labels.begin(), labels.end(), breathsibilance::Breath);
    }

    MockBridgeHost chromHost("Chromatic Track", 48000.0);
    chromHost.project = std::make_unique<Project>();
    populateTestProject(*chromHost.project, {60.0f, 62.0f});
    chromHost.project->setScaleMode(ScaleMode::Chromatic);
    chromHost.project->setPreferredScaleMode(ScaleMode::Chromatic);

    pitchnet::ipc::HttpControlBridge leadBridge(leadHost, instancesDir);
    pitchnet::ipc::HttpControlBridge harmBridge(harmHost, instancesDir);
    pitchnet::ipc::HttpControlBridge breathBridge(breathHost, instancesDir);
    pitchnet::ipc::HttpControlBridge chromBridge(chromHost, instancesDir);
    CHECK(leadBridge.start());
    CHECK(harmBridge.start());
    CHECK(breathBridge.start());
    CHECK(chromBridge.start());

    std::cout << "READY " << leadBridge.getPort() << " " << harmBridge.getPort() << std::endl;

    std::atomic<bool> stopRequested{false};
    std::thread stopper([&stopRequested]() {
        std::string line;
        std::getline(std::cin, line);
        stopRequested.store(true);
    });

    while (!stopRequested.load())
        juce::MessageManager::getInstance()->runDispatchLoopUntil(15);

    stopper.join();

    leadBridge.stop();
    harmBridge.stop();
    breathBridge.stop();
    chromBridge.stop();
}

void runAutomatedSuite()
{
    const auto tempDir = juce::File::getSpecialLocation(juce::File::tempDirectory)
                             .getChildFile("pitchnet_ipc_test_" + juce::Uuid().toDashedString());
    tempDir.createDirectory();

    MockBridgeHost host("Lead Vox", 48000.0);
    host.project = std::make_unique<Project>();
    populateTestProject(*host.project, {67.25f, 68.80f, 71.00f, 72.00f});

    auto bridge = std::make_unique<pitchnet::ipc::HttpControlBridge>(host, tempDir);
    CHECK(bridge->start());
    const int port = bridge->getPort();
    CHECK(port > 0);
    const auto descriptorFile = bridge->getDescriptorFile();
    CHECK(descriptorFile.existsAsFile());

    std::atomic<bool> workerDone{false};
    std::atomic<bool> workerPassed{false};
    std::string workerError;

    std::thread clientThread([&]() {
        try
        {
            // 1. Validate instance descriptor file schema
            {
                const auto text = descriptorFile.loadFileAsString();
                const auto desc = parseJsonOrFail(text.toStdString());
                CHECK(desc.isObject());
                CHECK(desc.getProperty("uuid", "").toString() == bridge->getUuid());
                CHECK(static_cast<int>(desc.getProperty("port", 0)) == port);
                CHECK(static_cast<int>(desc.getProperty("pid", 0)) > 0);
                CHECK(desc.getProperty("track_name", "").toString() == "Lead Vox");
                CHECK(desc.getProperty("format", "").toString() == "VST3");
                CHECK(std::abs(static_cast<double>(desc.getProperty("sample_rate", 0.0)) - 48000.0) < 0.01);
            }

            httplib::Client cli("127.0.0.1", port);
            cli.set_connection_timeout(5, 0);
            cli.set_read_timeout(5, 0);

            // 2. Security headers: Origin -> 403, forged Host -> 403, text/plain POST -> 415
            {
                httplib::Headers originHeaders = {{"Origin", "https://evil.example"}};
                auto r1 = cli.Get("/state", originHeaders);
                CHECK(r1 != nullptr && r1->status == 403);

                httplib::Headers hostHeaders = {{"Host", "evil.example"}};
                auto r2 = cli.Get("/state", hostHeaders);
                CHECK(r2 != nullptr && r2->status == 403);

                auto r3 = cli.Post("/notes/edit", "{\"ops\":[]}", "text/plain");
                CHECK(r3 != nullptr && r3->status == 415);

                httplib::Headers emptyHostHeaders = {{"Host", ""}};
                auto r4 = cli.Get("/state", emptyHostHeaders);
                CHECK(r4 != nullptr && r4->status == 403);

                std::string nulBody = "{\"ops\":[]}";
                nulBody.push_back('\0');
                auto r5 = cli.Post("/notes/edit", nulBody, "application/json");
                CHECK(r5 != nullptr && r5->status == 400);
            }

            // 3. GET /state
            {
                auto res = cli.Get("/state");
                CHECK(res != nullptr && res->status == 200);
                const auto state = parseJsonOrFail(res->body);
                CHECK(state.getProperty("track_name", "").toString() == "Lead Vox");
                CHECK(state.getProperty("key", "").toString() == "G");
                CHECK(state.getProperty("scale", "").toString() == "major");
                CHECK(std::abs(static_cast<double>(state.getProperty("bpm", 0.0)) - 124.0) < 0.01);
                CHECK(std::abs(static_cast<double>(state.getProperty("playhead_sec", -1.0)) - 2.5) < 0.01);
                CHECK(static_cast<int>(state.getProperty("region_count", 0)) == 1);
            }

            // 4. GET /notes
            std::vector<juce::int64> ids;
            {
                auto res = cli.Get("/notes");
                CHECK(res != nullptr && res->status == 200);
                const auto notesVar = parseJsonOrFail(res->body);
                const auto* arr = notesVar.getArray();
                CHECK(arr != nullptr && arr->size() == kNumNotes);

                const auto& n0 = arr->getReference(0);
                CHECK(static_cast<int>(n0.getProperty("midi_note", 0)) == 67);
                CHECK(std::abs(static_cast<double>(n0.getProperty("cents_offset", 0.0)) - 25.0) < 0.1);
                CHECK(static_cast<bool>(arr->getReference(3).getProperty("is_breath_or_sibilant", false)));

                for (const auto& item : *arr)
                    ids.push_back(static_cast<juce::int64>(item.getProperty("id", 0)));
            }

            // 5. POST /notes/edit: batch move + drift + formant + gain + single-step undo/redo
            {
                const std::string body =
                    "{\"ops\":["
                    "{\"type\":\"move_pitch\",\"ids\":[" + std::to_string(ids[0]) + "," + std::to_string(ids[1]) + "],\"value\":4.0},"
                    "{\"type\":\"scale_drift\",\"ids\":[" + std::to_string(ids[0]) + "],\"value\":0.4},"
                    "{\"type\":\"shift_formant\",\"ids\":[" + std::to_string(ids[0]) + "],\"value\":-2.5},"
                    "{\"type\":\"set_gain\",\"ids\":[" + std::to_string(ids[0]) + "],\"value\":-3.5}"
                    "]}";
                auto res = cli.Post("/notes/edit", body, "application/json");
                CHECK(res != nullptr && res->status == 200);
                const auto ack = parseJsonOrFail(res->body);
                CHECK(static_cast<bool>(ack.getProperty("ok", false)));
                CHECK(static_cast<int>(ack.getProperty("applied_ops", 0)) == 4);
                CHECK(static_cast<int>(ack.getProperty("notes_modified", 0)) == 2);

                auto notesRes = cli.Get("/notes");
                CHECK(notesRes != nullptr && notesRes->status == 200);
                auto notesParsed = parseJsonOrFail(notesRes->body);
                const auto* arr = notesParsed.getArray();
                CHECK(arr != nullptr);
                CHECK(static_cast<int>(arr->getReference(0).getProperty("midi_note", 0)) == 71);
                CHECK(std::abs(static_cast<double>(arr->getReference(0).getProperty("cents_offset", 0.0)) - 25.0) < 0.1);
                CHECK(std::abs(static_cast<double>(arr->getReference(0).getProperty("pitch_drift", 0.0)) - 0.4) < 0.01);
                CHECK(std::abs(static_cast<double>(arr->getReference(0).getProperty("formant_semitones", 0.0)) - (-2.5)) < 0.01);
                CHECK(std::abs(static_cast<double>(arr->getReference(0).getProperty("gain_db", 0.0)) - (-3.5)) < 0.01);
                CHECK(static_cast<int>(arr->getReference(1).getProperty("midi_note", 0)) == 73);

                invokeOnMessageThread([&]() {
                    CHECK(host.undoManager.canUndo());
                    const bool reqResynth = host.undoManager.undo();
                    CHECK(!reqResynth); // Handled internally; prevents double resynthesis in UI
                });

                notesRes = cli.Get("/notes");
                notesParsed = parseJsonOrFail(notesRes->body);
                arr = notesParsed.getArray();
                CHECK(arr != nullptr);
                CHECK(static_cast<int>(arr->getReference(0).getProperty("midi_note", 0)) == 67);
                CHECK(std::abs(static_cast<double>(arr->getReference(0).getProperty("pitch_drift", 0.0)) - 1.0) < 0.01);
                CHECK(std::abs(static_cast<double>(arr->getReference(0).getProperty("formant_semitones", 1.0))) < 0.01);
                CHECK(std::abs(static_cast<double>(arr->getReference(0).getProperty("gain_db", 1.0))) < 0.01);

                invokeOnMessageThread([&]() {
                    CHECK(host.undoManager.canRedo());
                    host.undoManager.redo();
                    host.undoManager.undo();
                });
            }

            // 6. Batch move_pitch + split_at preserves shifted pitch (no stale F0 wipe!)
            {
                const double splitTimeSec = static_cast<double>(framesToSeconds(kNoteFrames / 2));
                const std::string body =
                    "{\"ops\":["
                    "{\"type\":\"move_pitch\",\"ids\":[" + std::to_string(ids[0]) + "],\"value\":4.0},"
                    "{\"type\":\"split_at\",\"ids\":[" + std::to_string(ids[0]) + "],\"value\":" + std::to_string(splitTimeSec) + "}"
                    "]}";
                auto res = cli.Post("/notes/edit", body, "application/json");
                CHECK(res != nullptr && res->status == 200);
                CHECK(host.lastNoteListChanged);

                auto notesRes = cli.Get("/notes");
                const auto parsed = parseJsonOrFail(notesRes->body);
                const auto* arr = parsed.getArray();
                CHECK(arr != nullptr && arr->size() == kNumNotes + 1);
                CHECK(static_cast<int>(arr->getReference(0).getProperty("midi_note", 0)) == 71);
                CHECK(static_cast<int>(arr->getReference(1).getProperty("midi_note", 0)) == 71);

                invokeOnMessageThread([&]() {
                    host.undoManager.undo();
                    CHECK(host.project->getNotes().size() == static_cast<size_t>(kNumNotes));
                });
                notesRes = cli.Get("/notes");
                const auto afterUndo = parseJsonOrFail(notesRes->body);
                CHECK(static_cast<int>(afterUndo.getArray()->getReference(0).getProperty("midi_note", 0)) == 67);
            }

            // 7. split_at + merge_ids + undo
            {
                const double splitTimeSec = static_cast<double>(framesToSeconds(kNoteFrames / 2));
                const std::string splitBody =
                    "{\"ops\":[{\"type\":\"split_at\",\"ids\":[" + std::to_string(ids[0]) +
                    "],\"value\":" + std::to_string(splitTimeSec) + "}]}";
                auto splitRes = cli.Post("/notes/edit", splitBody, "application/json");
                CHECK(splitRes != nullptr && splitRes->status == 200);

                auto notesRes = cli.Get("/notes");
                const auto afterSplit = parseJsonOrFail(notesRes->body);
                const auto* arr = afterSplit.getArray();
                CHECK(arr != nullptr && arr->size() == kNumNotes + 1);
                const auto leftId = static_cast<juce::int64>(arr->getReference(0).getProperty("id", 0));
                const auto rightId = static_cast<juce::int64>(arr->getReference(1).getProperty("id", 0));
                CHECK(leftId == ids[0] && rightId != ids[0]);

                const std::string mergeBody =
                    "{\"ops\":[{\"type\":\"merge_ids\",\"ids\":[" + std::to_string(leftId) + "," + std::to_string(rightId) + "]}]}";
                auto mergeRes = cli.Post("/notes/edit", mergeBody, "application/json");
                CHECK(mergeRes != nullptr && mergeRes->status == 200);

                notesRes = cli.Get("/notes");
                const auto afterMerge = parseJsonOrFail(notesRes->body);
                CHECK(afterMerge.getArray()->size() == kNumNotes);

                invokeOnMessageThread([&]() {
                    host.undoManager.undo();
                    CHECK(host.project->getNotes().size() == static_cast<size_t>(kNumNotes + 1));
                    host.undoManager.undo();
                    CHECK(host.project->getNotes().size() == static_cast<size_t>(kNumNotes));
                });
            }

            // 8. scale_drift & shift_formant preserve lastNonMacroMidiNote and macroPitchCenter
            {
                invokeOnMessageThread([&]() {
                    auto* n = host.project->findNoteById(ids[0]);
                    CHECK(n != nullptr);
                    n->setLastNonMacroMidiNote(67.25f);
                    n->setMidiNoteFromPitchCorrection(67.0f);
                    n->setMacroPitchCenter(100.0f);
                });

                const std::string driftBody =
                    "{\"ops\":[{\"type\":\"scale_drift\",\"ids\":[" + std::to_string(ids[0]) + "],\"value\":0.3},"
                    "{\"type\":\"shift_formant\",\"ids\":[" + std::to_string(ids[0]) + "],\"value\":-1.5}]}";
                auto res = cli.Post("/notes/edit", driftBody, "application/json");
                CHECK(res != nullptr && res->status == 200);

                invokeOnMessageThread([&]() {
                    auto* n = host.project->findNoteById(ids[0]);
                    CHECK(std::abs(n->getLastNonMacroMidiNote() - 67.25f) < 0.001f);
                    CHECK(std::abs(n->getMacroPitchCenter() - 100.0f) < 0.001f);
                    host.undoManager.undo();
                    // Reset for later quantize test
                    n->setMidiNote(67.25f);
                    n->setPitchDrift(1.0f);
                    n->setFormantShift(0.0f);
                });
            }

            // 9. move_pitch respects pitchOffset clamping
            {
                invokeOnMessageThread([&]() {
                    auto* n = host.project->findNoteById(ids[2]);
                    n->setMidiNote(94.0f);
                    n->setPitchOffset(2.0f); // Adjusted = 96.0 (MAX_MIDI_NOTE)
                });
                const std::string body =
                    "{\"ops\":[{\"type\":\"move_pitch\",\"ids\":[" + std::to_string(ids[2]) + "],\"value\":5.0}]}";
                auto res = cli.Post("/notes/edit", body, "application/json");
                CHECK(res != nullptr && res->status == 200);
                invokeOnMessageThread([&]() {
                    auto* n = host.project->findNoteById(ids[2]);
                    CHECK(std::abs(n->getAdjustedMidiNote() - 96.0f) < 0.001f);
                    host.undoManager.undo();
                    n->setMidiNote(71.0f);
                    n->setPitchOffset(0.0f);
                });
            }

            // 10. Atomic snapshot rollback leaves notes AND dirty flags untouched
            {
                invokeOnMessageThread([&]() {
                    host.project->clearAllDirty();
                });
                const std::string badBatch =
                    "{\"ops\":["
                    "{\"type\":\"move_pitch\",\"ids\":[" + std::to_string(ids[2]) + "],\"value\":5.0},"
                    "{\"type\":\"move_pitch\",\"ids\":[999999],\"value\":2.0}"
                    "]}";
                auto res = cli.Post("/notes/edit", badBatch, "application/json");
                CHECK(res != nullptr && res->status == 400);

                invokeOnMessageThread([&]() {
                    auto* n = host.project->findNoteById(ids[2]);
                    CHECK(std::abs(n->getMidiNote() - 71.0f) < 0.001f);
                    CHECK(!n->isDirty());
                    CHECK(!host.project->hasF0DirtyRange());
                });
            }

            // 11. POST /notes/quantize edge cases
            {
                // Empty object -> 400
                auto emptyRes = cli.Post("/notes/quantize", "{}", "application/json");
                CHECK(emptyRes != nullptr && emptyRes->status == 400);

                // Explicit empty note_ids -> 0 modified, no undo step pushed
                size_t canUndoCount = 0;
                invokeOnMessageThread([&]() {
                    host.undoManager.clear();
                    canUndoCount = host.undoManager.canUndo() ? 1 : 0;
                });
                auto noopRes = cli.Post("/notes/quantize", "{\"note_ids\":[],\"center_pct\":100}", "application/json");
                CHECK(noopRes != nullptr && noopRes->status == 200);
                const auto noopAck = parseJsonOrFail(noopRes->body);
                CHECK(static_cast<int>(noopAck.getProperty("notes_modified", -1)) == 0);
                invokeOnMessageThread([&]() {
                    CHECK(!host.undoManager.canUndo());
                });
                juce::ignoreUnused(canUndoCount);

                // Duplicate IDs deduplicated; omitted drift_pct reported as null; undo restores macroPitchCenter & pitchOffset
                invokeOnMessageThread([&]() {
                    auto* n0 = host.project->findNoteById(ids[0]);
                    n0->setLastNonMacroMidiNote(67.25f);
                    n0->setPitchOffset(0.25f); // adjusted = 67.50
                    n0->setMacroPitchCenter(0.0f);
                });
                const std::string qBody =
                    "{\"note_ids\":[" + std::to_string(ids[0]) + "," + std::to_string(ids[0]) + "," + std::to_string(ids[1]) + "],"
                    "\"scale_pcs\":[7,9,11,0,2,4,6],\"center_pct\":80}";
                auto qRes = cli.Post("/notes/quantize", qBody, "application/json");
                CHECK(qRes != nullptr && qRes->status == 200);
                const auto qAck = parseJsonOrFail(qRes->body);
                CHECK(static_cast<int>(qAck.getProperty("notes_modified", 0)) == 2);
                CHECK(qAck.getProperty("drift_pct", 99.0).isVoid());

                invokeOnMessageThread([&]() {
                    auto* n0 = host.project->findNoteById(ids[0]);
                    CHECK(std::abs(n0->getMacroPitchCenter() - 80.0f) < 0.01f);
                    // pitchOffset is preserved so repeated quantize calls stay consistent.
                    CHECK(std::abs(n0->getPitchOffset() - 0.25f) < 0.001f);
                });

                // Re-quantizing to 0% restores adjusted pitch back to 67.50
                const std::string qZeroBody =
                    "{\"note_ids\":[" + std::to_string(ids[0]) + "],\"scale_pcs\":[7,9,11,0,2,4,6],\"center_pct\":0}";
                auto qZeroRes = cli.Post("/notes/quantize", qZeroBody, "application/json");
                CHECK(qZeroRes != nullptr && qZeroRes->status == 200);
                invokeOnMessageThread([&]() {
                    auto* n0 = host.project->findNoteById(ids[0]);
                    CHECK(std::abs(n0->getAdjustedMidiNote() - 67.50f) < 0.01f);
                    host.undoManager.undo();
                    host.undoManager.undo();
                    CHECK(std::abs(n0->getMacroPitchCenter()) < 0.01f);
                    CHECK(std::abs(n0->getPitchOffset() - 0.25f) < 0.001f);
                    n0->setPitchOffset(0.0f);
                });

                // Structural edit during active interactive UI drag returns 409 Conflict.
                invokeOnMessageThread([&]() { host.dragActive = true; });
                const double splitSec = static_cast<double>(framesToSeconds(kNoteFrames / 2));
                auto dragRes = cli.Post(
                    "/notes/edit",
                    "{\"ops\":[{\"type\":\"split_at\",\"ids\":[" + std::to_string(ids[0]) + "],\"value\":" + std::to_string(splitSec) + "}]}",
                    "application/json");
                CHECK(dragRes != nullptr && dragRes->status == 409);
                invokeOnMessageThread([&]() { host.dragActive = false; });
            }

            // 12. Strict JSON int validation rejects 1e30, fractional floats, booleans
            {
                auto r1 = cli.Post("/capture/regions", "{\"start_sample\":1e30,\"end_sample\":2e30}", "application/json");
                CHECK(r1 != nullptr && r1->status == 400);
                auto r2 = cli.Post("/capture/regions", "{\"start_sample\":1.7,\"end_sample\":100}", "application/json");
                CHECK(r2 != nullptr && r2->status == 400);
                auto r3 = cli.Post("/capture/regions", "{\"start_sample\":true,\"end_sample\":100}", "application/json");
                CHECK(r3 != nullptr && r3->status == 400);
                auto r4 = cli.Post("/notes/edit", "{\"ops\":[{\"type\":\"move_pitch\",\"ids\":[1.5],\"value\":1}]}", "application/json");
                CHECK(r4 != nullptr && r4->status == 400);
                auto r5 = cli.Post("/notes/edit", "{\"ops\":[{\"type\":\"move_pitch\",\"ids\":[1e30],\"value\":1}]}", "application/json");
                CHECK(r5 != nullptr && r5->status == 400);
                auto r6 = cli.Post("/notes/quantize", "{\"scale_pcs\":[1e30],\"center_pct\":50}", "application/json");
                CHECK(r6 != nullptr && r6->status == 400);
                auto r7 = cli.Post("/notes/edit", "{\"ops\":[{\"type\":\"split_at\",\"ids\":[" + std::to_string(ids[0]) + "],\"value\":1e15}]}", "application/json");
                CHECK(r7 != nullptr && r7->status == 400);
            }

            // 13. Non-zero timelineOffsetSeconds reflected in GET /notes and split_at
            {
                invokeOnMessageThread([&]() {
                    host.timelineOffsetSec = 10.0;
                });
                auto notesRes = cli.Get("/notes");
                const auto parsed = parseJsonOrFail(notesRes->body);
                const double start0 = static_cast<double>(parsed.getArray()->getReference(0).getProperty("start_sec", 0.0));
                CHECK(std::abs(start0 - 10.0) < 0.01);

                const double splitAt = 10.0 + static_cast<double>(framesToSeconds(kNoteFrames / 2));
                const std::string body =
                    "{\"ops\":[{\"type\":\"split_at\",\"ids\":[" + std::to_string(ids[0]) + "],\"value\":" + std::to_string(splitAt) + "}]}";
                auto sRes = cli.Post("/notes/edit", body, "application/json");
                CHECK(sRes != nullptr && sRes->status == 200);
                invokeOnMessageThread([&]() {
                    host.undoManager.undo();
                    host.timelineOffsetSec = 0.0;
                });
            }

            // 14. POST /capture/regions valid & invalid
            {
                auto res = cli.Post("/capture/regions", "{\"start_sample\":0,\"end_sample\":480000}", "application/json");
                CHECK(res != nullptr && res->status == 200);
                CHECK(host.captureTriggerCount == 1);
                CHECK(host.lastCaptureStart == 0 && host.lastCaptureEnd == 480000);

                auto badRes = cli.Post("/capture/regions", "{\"start_sample\":100,\"end_sample\":50}", "application/json");
                CHECK(badRes != nullptr && badRes->status == 400);
            }

            // 15. Descriptor refresh + 409 when no project
            {
                invokeOnMessageThread([&]() {
                    host.trackName = "Lead Vox Main";
                    bridge->refreshDescriptor();
                    host.project.reset();
                });
                const auto desc = parseJsonOrFail(descriptorFile.loadFileAsString().toStdString());
                CHECK(desc.getProperty("track_name", "").toString() == "Lead Vox Main");

                auto res = cli.Post("/notes/quantize", "{\"center_pct\":100}", "application/json");
                CHECK(res != nullptr && res->status == 409);
            }

            workerPassed.store(true);
        }
        catch (const std::exception& e)
        {
            workerError = e.what();
        }

        workerDone.store(true);
    });

    while (!workerDone.load())
        juce::MessageManager::getInstance()->runDispatchLoopUntil(10);
    clientThread.join();

    if (!workerError.empty())
        std::cerr << "Worker error: " << workerError << "\n";
    CHECK(workerPassed.load());

    // 16. Restart safety & concurrent refreshDescriptorAsync() + stop() stress
    for (int i = 0; i < 5; ++i)
    {
        host.project = std::make_unique<Project>();
        populateTestProject(*host.project, {60.0f});
        bridge->stop();
        CHECK(!descriptorFile.existsAsFile());
        CHECK(bridge->start());
        CHECK(descriptorFile.existsAsFile());
        std::thread spammer([&]() {
            for (int j = 0; j < 20; ++j)
                bridge->refreshDescriptorAsync();
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        bridge->stop();
        spammer.join();
        juce::MessageManager::getInstance()->runDispatchLoopUntil(10);
        CHECK(!descriptorFile.existsAsFile());
    }

    bridge.reset();
    CHECK(!descriptorFile.existsAsFile());
    tempDir.deleteRecursively();

    std::cout << "HttpControlBridgeTests passed!\n";
}

} // namespace

int main(int argc, char** argv)
{
    juce::ScopedJuceInitialiser_GUI juceInit;

    if (argc >= 2 && std::string(argv[1]) == "--serve")
    {
        juce::File dir = (argc >= 3)
            ? juce::File(juce::String::fromUTF8(argv[2]))
            : pitchnet::ipc::getDefaultInstancesDir();
        runServeFixtureMode(dir);
        return 0;
    }

    runAutomatedSuite();
    return 0;
}
