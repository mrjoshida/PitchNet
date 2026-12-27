#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#endif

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
#if !JUCE_WINDOWS
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace
{

constexpr int kNoteFrames = 40;
constexpr int kNumNotes = 4;

void populateTestProject(Project& project, const std::vector<float>& midiNotes, double timelineOffsetSec = 0.0)
{
    project.clearNotes();
    project.setProjectKey(7, ScaleMode::Major); // G major; leave scaleMode at default Chromatic UI toggle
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
    int getRegionCount() const override
    {
        if (!captureRegions.empty())
            return static_cast<int>(captureRegions.size());
        return project ? 1 : 0;
    }
    std::vector<pitchnet::ipc::CaptureRegionInfo> getCaptureRegions() const override
    {
        return captureRegions;
    }
    double getTimelineOffsetSeconds() const override { return timelineOffsetSec; }
    bool isInteractiveDragActive() const override { return dragActive; }
    bool isActiveProjectHydratedForEditing() const override { return hydrated; }
    juce::String getActiveRegionKey() const override { return regionKey; }
    bool shouldPublishDescriptor() const override { return publishDescriptor; }
    juce::String getInstanceRole() const override { return instanceRole; }
    bool isAraBound() const override { return araBound; }
    juce::StringArray getAraRoles() const override { return araRoles; }
    bool hasEditorOpen() const override { return editorOpen; }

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
        const bool intersects = std::any_of(
            captureRegions.begin(), captureRegions.end(),
            [&](const pitchnet::ipc::CaptureRegionInfo& r) {
                return r.startSample < endSample && r.endSample > startSample;
            });
        if (intersects)
            return {true, "reanalysis_triggered", {}};
        captureRegions.push_back(pitchnet::ipc::CaptureRegionInfo{
            startSample,
            endSample,
            sampleRate > 0.0 ? static_cast<double>(startSample) / sampleRate : 0.0,
            sampleRate > 0.0 ? static_cast<double>(endSample) / sampleRate : 0.0,
            sampleRate,
            true,
            false});
        return {true, "reanalysis_triggered", {}};
    }

    juce::String trackName;
    double sampleRate = 48000.0;
    double bpm = 124.0;
    double playheadSec = 2.5;
    double timelineOffsetSec = 0.0;
    bool dragActive = false;
    bool hydrated = true;
    juce::String regionKey;
    bool publishDescriptor = true;
    juce::String instanceRole = "primary";
    bool araBound = false;
    juce::StringArray araRoles;
    bool editorOpen = false;
    std::unique_ptr<Project> project;
    std::vector<pitchnet::ipc::CaptureRegionInfo> captureRegions;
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
    CHECK(cv.wait_for(lk, std::chrono::seconds(10), [&]() { return done; }));
}

void runServeFixtureMode(const juce::File& instancesDir, bool withStub)
{
    MockBridgeHost leadHost("Lead Vox", 48000.0);
    leadHost.project = std::make_unique<Project>();
    populateTestProject(*leadHost.project, {67.22f, 69.15f, 71.0f, 72.0f});

    MockBridgeHost stubHost("Lead Vox", 48000.0);
    stubHost.instanceRole = "ara_playback_stub";
    stubHost.araBound = true;
    stubHost.araRoles.add("playback");
    stubHost.publishDescriptor = true; // Simulate legacy pre-suppression descriptor on disk.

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

    MockBridgeHost pentHost("Pentatonic Track", 48000.0);
    pentHost.project = std::make_unique<Project>();
    populateTestProject(*pentHost.project, {60.0f, 62.0f});
    pentHost.project->setProjectKey(0, ScaleMode::MajorPentatonic);

    pitchnet::ipc::HttpControlBridge leadBridge(leadHost, instancesDir);
    pitchnet::ipc::HttpControlBridge stubBridge(stubHost, instancesDir);
    pitchnet::ipc::HttpControlBridge harmBridge(harmHost, instancesDir);
    pitchnet::ipc::HttpControlBridge breathBridge(breathHost, instancesDir);
    pitchnet::ipc::HttpControlBridge pentBridge(pentHost, instancesDir);
    CHECK(leadBridge.start());
    if (withStub)
        CHECK(stubBridge.start());
    CHECK(harmBridge.start());
    CHECK(breathBridge.start());
    CHECK(pentBridge.start());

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
    if (withStub)
        stubBridge.stop();
    harmBridge.stop();
    breathBridge.stop();
    pentBridge.stop();
}

void runDispatchLoopUntilPredicate(const std::function<bool()>& pred, int timeoutMs = 10000)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    while (!pred())
    {
        CHECK(std::chrono::steady_clock::now() < deadline);
        juce::MessageManager::getInstance()->runDispatchLoopUntil(10);
    }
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
                CHECK(desc.getProperty("role", "").toString() == "primary");
                CHECK(static_cast<bool>(desc.getProperty("ara_bound", true)) == false);
                CHECK(desc.getProperty("ara_roles", juce::var()).isArray());
                CHECK(static_cast<bool>(desc.getProperty("has_editor", true)) == false);
                CHECK(static_cast<bool>(desc.getProperty("has_project", false)) == true);
                CHECK(static_cast<int>(desc.getProperty("note_count", 0)) == 4);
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
                auto r8 = cli.Post("/notes/edit", "{\"ops\":[{\"type\":\"move_pitch\",\"ids\":[" + std::to_string(ids[0]) + "],\"value\":1e39}]}", "application/json");
                CHECK(r8 != nullptr && r8->status == 400);
                auto r9 = cli.Post("/notes/edit", "{\"ops\":[{\"type\":\"move_pitch\",\"ids\":[" + std::to_string(ids[0]) + "],\"value\":-121}]}", "application/json");
                CHECK(r9 != nullptr && r9->status == 400);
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

            // 14. POST /capture/regions valid & invalid + GET /state capture_regions
            {
                auto res = cli.Post("/capture/regions", "{\"start_sample\":0,\"end_sample\":480000}", "application/json");
                CHECK(res != nullptr && res->status == 200);
                const auto capJson = parseJsonOrFail(res->body);
                CHECK(static_cast<int>(capJson.getProperty("region_count", 0)) == 1);
                CHECK(host.captureTriggerCount == 1);
                CHECK(host.lastCaptureStart == 0 && host.lastCaptureEnd == 480000);

                auto stRes = cli.Get("/state");
                CHECK(stRes != nullptr && stRes->status == 200);
                const auto stJson = parseJsonOrFail(stRes->body);
                const auto crVar = stJson.getProperty("capture_regions", juce::var());
                const auto* crArr = crVar.getArray();
                CHECK(crArr != nullptr && crArr->size() == 1);
                CHECK(static_cast<juce::int64>(crArr->getReference(0).getProperty("end_sample", 0)) == 480000);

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

            // 15b. Security & edge-case regressions (C1, C2, H1, H2, M3, L1)
            {
                juce::int64 firstId = 0;
                invokeOnMessageThread([&]() {
                    host.project = std::make_unique<Project>();
                    populateTestProject(*host.project, {67.25f, 68.80f, 71.00f, 72.00f});
                    firstId = host.project->getNotes().front().getId();
                    host.dragActive = false;
                    host.hydrated = true;
                    host.regionKey = "mod_region_42";
                });
                const std::string firstIdStr = std::to_string(firstId);

                // M3: GET /state reports detected/project key & scale even when scaleMode is default Chromatic
                auto stRes = cli.Get("/state");
                CHECK(stRes != nullptr && stRes->status == 200);
                const auto stJson = parseJsonOrFail(stRes->body);
                CHECK(stJson.getProperty("key", "").toString() == "G");
                CHECK(stJson.getProperty("scale", "").toString() == "major");

                // C2: Non-structural edit and quantize rejected with 409 while drag/popup active
                invokeOnMessageThread([&]() { host.dragActive = true; });
                auto dragEdit = cli.Post(
                    "/notes/edit",
                    "{\"ops\":[{\"type\":\"move_pitch\",\"ids\":[" + firstIdStr + "],\"value\":2.0}]}",
                    "application/json");
                CHECK(dragEdit != nullptr && dragEdit->status == 409);
                auto dragQuant = cli.Post("/notes/quantize", "{\"center_pct\":100}", "application/json");
                CHECK(dragQuant != nullptr && dragQuant->status == 409);
                invokeOnMessageThread([&]() { host.dragActive = false; });

                // H1: Unhydrated project rejected with 409
                invokeOnMessageThread([&]() { host.hydrated = false; });
                auto unhydEdit = cli.Post(
                    "/notes/edit",
                    "{\"ops\":[{\"type\":\"move_pitch\",\"ids\":[" + firstIdStr + "],\"value\":2.0}]}",
                    "application/json");
                CHECK(unhydEdit != nullptr && unhydEdit->status == 409);
                auto unhydQuant = cli.Post("/notes/quantize", "{\"center_pct\":100}", "application/json");
                CHECK(unhydQuant != nullptr && unhydQuant->status == 409);
                invokeOnMessageThread([&]() { host.hydrated = true; });

                // L1: BatchSnapshot restores audioData.baseF0 on rollback after split_at + failing op
                std::vector<float> baseF0Before;
                invokeOnMessageThread([&]() {
                    baseF0Before = host.project->getAudioData().baseF0;
                });
                const double splitSec = static_cast<double>(framesToSeconds(kNoteFrames / 2));
                const std::string failBatch =
                    "{\"ops\":["
                    "{\"type\":\"move_pitch\",\"ids\":[" + firstIdStr + "],\"value\":3.0},"
                    "{\"type\":\"split_at\",\"ids\":[" + firstIdStr + "],\"value\":" + std::to_string(splitSec) + "},"
                    "{\"type\":\"bogus_op\",\"ids\":[" + firstIdStr + "]}"
                    "]}";
                auto failRes = cli.Post("/notes/edit", failBatch, "application/json");
                CHECK(failRes != nullptr && failRes->status == 400);
                invokeOnMessageThread([&]() {
                    CHECK(host.project->getAudioData().baseF0 == baseF0Before);
                    CHECK(host.project->getNotes().size() == kNumNotes);
                });

                // H2: ownsProjectContext() survives decorateAction returning nullptr, and removeContext prunes it
                invokeOnMessageThread([&]() {
                    host.undoManager.clear();
                    host.undoManager.decorateAction = [](std::unique_ptr<UndoableAction> a) {
                        return a->ownsProjectContext() ? std::move(a) : std::unique_ptr<UndoableAction>{};
                    };
                });
                auto ownedEdit = cli.Post(
                    "/notes/edit",
                    "{\"ops\":[{\"type\":\"move_pitch\",\"ids\":[" + firstIdStr + "],\"value\":1.0}]}",
                    "application/json");
                CHECK(ownedEdit != nullptr && ownedEdit->status == 200);
                auto ownedQuant = cli.Post(
                    "/notes/quantize",
                    "{\"note_ids\":[" + firstIdStr + "],\"center_pct\":50}",
                    "application/json");
                CHECK(ownedQuant != nullptr && ownedQuant->status == 200);
                invokeOnMessageThread([&]() {
                    CHECK(host.undoManager.canUndo());
                    host.undoManager.removeContext("other_region");
                    CHECK(host.undoManager.canUndo());
                    host.undoManager.removeContext("mod_region_42");
                    CHECK(!host.undoManager.canUndo());
                    host.undoManager.decorateAction = nullptr;
                });

                // L24: Empty scale_pcs array must be rejected with 400
                auto emptyScaleRes = cli.Post("/notes/quantize", "{\"scale_pcs\":[],\"center_pct\":50}", "application/json");
                CHECK(emptyScaleRes != nullptr && emptyScaleRes->status == 400);

                // C1: Raw TCP keep-alive smuggling + duplicate/signed headers must be rejected
#if !JUCE_WINDOWS
                auto sendRawTcp = [port](const std::string& raw) -> std::string {
                    const int sock = ::socket(AF_INET, SOCK_STREAM, 0);
                    CHECK(sock >= 0);
                    timeval tv{};
                    tv.tv_sec = 2;
                    tv.tv_usec = 0;
                    CHECK(::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0);
                    sockaddr_in addr{};
                    addr.sin_family = AF_INET;
                    addr.sin_port = htons(static_cast<uint16_t>(port));
                    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
                    CHECK(::connect(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
                    const char* ptr = raw.data();
                    std::size_t rem = raw.size();
                    while (rem > 0)
                    {
                        const ssize_t n = ::send(sock, ptr, rem, 0);
                        CHECK(n > 0);
                        ptr += n;
                        rem -= static_cast<std::size_t>(n);
                    }
                    std::string resp;
                    char buf[4096];
                    for (;;)
                    {
                        const ssize_t n = ::recv(sock, buf, sizeof(buf), 0);
                        if (n <= 0)
                            break;
                        resp.append(buf, static_cast<std::size_t>(n));
                    }
                    ::close(sock);
                    return resp;
                };

                float pitchBeforeSmuggle = 0.0f;
                invokeOnMessageThread([&]() {
                    if (auto* n = host.project->findNoteById(firstId))
                        pitchBeforeSmuggle = n->getMidiNote();
                });

                const std::string smuggledJson =
                    "{\"ops\":[{\"type\":\"move_pitch\",\"ids\":[" + firstIdStr + "],\"value\":12}]}";
                const std::string smuggledBody =
                    "POST /notes/edit HTTP/1.1\r\n"
                    "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                    "Content-Type: application/json\r\n"
                    "Content-Length: " + std::to_string(smuggledJson.size()) + "\r\n"
                    "Connection: close\r\n\r\n" + smuggledJson;
                const std::string outerReq =
                    "POST /notes/edit HTTP/1.1\r\n"
                    "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                    "Origin: https://evil.example\r\n"
                    "Content-Type: text/plain\r\n"
                    "Content-Length: " + std::to_string(smuggledBody.size()) + "\r\n"
                    "Connection: keep-alive\r\n\r\n" + smuggledBody;
                const auto smuggleResp = sendRawTcp(outerReq);
                CHECK(smuggleResp.find("403") != std::string::npos);
                CHECK(smuggleResp.find("200 OK") == std::string::npos);
                invokeOnMessageThread([&]() {
                    auto* n = host.project->findNoteById(firstId);
                    CHECK(n != nullptr && std::abs(n->getMidiNote() - pitchBeforeSmuggle) < 0.001f);
                });

                const std::string dupOrigin =
                    "GET /state HTTP/1.1\r\n"
                    "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                    "Origin: \r\n"
                    "Origin: https://evil.example\r\n"
                    "Connection: close\r\n\r\n";
                CHECK(sendRawTcp(dupOrigin).find("403") != std::string::npos);

                const std::string dupHost =
                    "GET /state HTTP/1.1\r\n"
                    "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                    "Host: evil.example\r\n"
                    "Connection: close\r\n\r\n";
                CHECK(sendRawTcp(dupHost).find("403") != std::string::npos);

                const std::string signedLen =
                    "POST /notes/edit HTTP/1.1\r\n"
                    "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                    "Content-Type: application/json\r\n"
                    "Content-Length: +10\r\n"
                    "Connection: close\r\n\r\n"
                    "{\"ops\":[]}";
                CHECK(sendRawTcp(signedLen).find("400") != std::string::npos);

                const std::string missingLen =
                    "POST /notes/edit HTTP/1.1\r\n"
                    "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                    "Content-Type: application/json\r\n"
                    "Connection: close\r\n\r\n";
                CHECK(sendRawTcp(missingLen).find("411") != std::string::npos);

                const std::string oversizedLen =
                    "POST /notes/edit HTTP/1.1\r\n"
                    "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                    "Content-Type: application/json\r\n"
                    "Content-Length: 4194305\r\n"
                    "Connection: close\r\n\r\n";
                CHECK(sendRawTcp(oversizedLen).find("413") != std::string::npos);

                const std::string http10NoHost =
                    "GET /state HTTP/1.0\r\n\r\n";
                CHECK(sendRawTcp(http10NoHost).find("400") != std::string::npos);
#endif
            }

            workerPassed.store(true);
        }
        catch (const std::exception& e)
        {
            workerError = e.what();
        }

        workerDone.store(true);
    });

    runDispatchLoopUntilPredicate([&]() { return workerDone.load(); }, 15000);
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
        std::atomic<bool> spamStarted{false};
        std::thread spammer([&]() {
            spamStarted.store(true);
            for (int j = 0; j < 20; ++j)
                bridge->refreshDescriptorAsync();
        });
        while (!spamStarted.load())
            std::this_thread::yield();
        bridge->stop();
        spammer.join();
        juce::MessageManager::getInstance()->runDispatchLoopUntil(10);
        CHECK(!descriptorFile.existsAsFile());
    }

    // 16a. Undo action pushed before bridge stop()/start() remains live until bridge destruction.
    {
        host.project = std::make_unique<Project>();
        populateTestProject(*host.project, {67.0f});
        host.undoManager.clear();
        const int notifsBeforeUndo = host.editNotifications;
        const auto noteId = host.project->getNotes().front().getId();
        CHECK(bridge->start());
        const int livePort = bridge->getPort();
        std::atomic<bool> editDone{false};
        std::atomic<bool> editOk{false};
        std::thread editThread([&]() {
            httplib::Client cli("127.0.0.1", livePort);
            cli.set_connection_timeout(5, 0);
            cli.set_read_timeout(5, 0);
            auto r = cli.Post(
                "/notes/edit",
                "{\"ops\":[{\"type\":\"move_pitch\",\"ids\":[" + std::to_string(noteId) + "],\"value\":2.0}]}",
                "application/json");
            editOk.store(r != nullptr && r->status == 200);
            editDone.store(true);
        });
        runDispatchLoopUntilPredicate([&]() { return editDone.load(); }, 10000);
        editThread.join();
        CHECK(editOk.load());
        CHECK(std::abs(host.project->findNoteById(noteId)->getMidiNote() - 69.0f) < 0.001f);

        bridge->stop();
        CHECK(bridge->start());
        CHECK(host.undoManager.canUndo());
        const int beforeUndoCalls = host.editNotifications;
        host.undoManager.undo();
        CHECK(std::abs(host.project->findNoteById(noteId)->getMidiNote() - 67.0f) < 0.001f);
        CHECK(host.editNotifications > beforeUndoCalls);
        CHECK(host.editNotifications > notifsBeforeUndo);
        bridge->stop();
    }

    // 16b. Descriptor suppression toggle (ARA playback stub true -> false -> true)
    {
        CHECK(bridge->start());
        const int restartedPort = bridge->getPort();
        CHECK(restartedPort > 0);
        host.araBound = true;
        host.araRoles = juce::StringArray{"playback"};
        host.instanceRole = "ara_playback_stub";
        host.publishDescriptor = false;
        bridge->refreshDescriptor();
        CHECK(!descriptorFile.existsAsFile());
        CHECK(bridge->isRunning());

        host.instanceRole = "primary";
        host.araRoles = juce::StringArray{"playback", "editor_view"};
        host.editorOpen = true;
        host.publishDescriptor = true;
        bridge->refreshDescriptor();
        CHECK(descriptorFile.existsAsFile());

        const auto updated = parseJsonOrFail(descriptorFile.loadFileAsString().toStdString());
        CHECK(updated.getProperty("role", "").toString() == "primary");
        CHECK(static_cast<bool>(updated.getProperty("ara_bound", false)) == true);
        CHECK(static_cast<bool>(updated.getProperty("has_editor", false)) == true);
        const auto* rolesArr = updated.getProperty("ara_roles", juce::var()).getArray();
        CHECK(rolesArr != nullptr && rolesArr->size() == 2);

        // Verify /state exposes the same additive fields
        std::atomic<bool> stateDone{false};
        std::atomic<bool> stateOk{false};
        std::thread stateThread([&]() {
            httplib::Client cli("127.0.0.1", restartedPort);
            cli.set_connection_timeout(5, 0);
            cli.set_read_timeout(5, 0);
            auto r = cli.Get("/state");
            if (r != nullptr && r->status == 200)
            {
                const auto s = parseJsonOrFail(r->body);
                stateOk.store(
                    s.getProperty("role", "").toString() == "primary" &&
                    static_cast<bool>(s.getProperty("ara_bound", false)) == true &&
                    static_cast<bool>(s.getProperty("has_editor", false)) == true &&
                    static_cast<bool>(s.getProperty("has_project", false)) == true &&
                    static_cast<int>(s.getProperty("note_count", 0)) == 1 &&
                    s.getProperty("ara_roles", juce::var()).getArray() != nullptr &&
                    s.getProperty("ara_roles", juce::var()).getArray()->size() == 2);
            }
            stateDone.store(true);
        });
        runDispatchLoopUntilPredicate([&]() { return stateDone.load(); }, 10000);
        stateThread.join();
        CHECK(stateOk.load());

        // L4: Truncated descriptor file must be rewritten even when JSON matches lastWrittenDescriptorJson
        CHECK(descriptorFile.replaceWithText("", false, false, "\n"));
        CHECK(descriptorFile.getSize() == 0);
        bridge->refreshDescriptor();
        CHECK(descriptorFile.getSize() > 10);
        const auto rewritten = parseJsonOrFail(descriptorFile.loadFileAsString().toStdString());
        CHECK(rewritten.getProperty("role", "").toString() == "primary");

        host.araBound = false;
        host.araRoles.clear();
        host.editorOpen = false;
    }

    bridge.reset();
    CHECK(!descriptorFile.existsAsFile());

    // 16b2. Unresolved quantize returns 409 without pushing undo; orphaned split undo preserves secondNote.
    {
        Project qProj;
        populateTestProject(qProj, {67.25f, 69.0f});
        PitchUndoManager qUm(16);
        int notifyCount = 0;
        pitchnet::ipc::EditContext nullCtx;
        nullCtx.resolveProject = []() -> Project* { return nullptr; };
        nullCtx.onChanged = [&](Project&, bool, bool) { ++notifyCount; };
        const auto qVar = parseJsonOrFail("{\"center_pct\":100}");
        const auto qRes = pitchnet::ipc::NoteEditEngine::applyQuantize(qProj, &qUm, qVar, nullCtx);
        CHECK(qRes.statusCode == 409);
        CHECK(!qUm.canUndo());
        CHECK(notifyCount == 0);

        Project sProj;
        populateTestProject(sProj, {67.0f});
        PitchUndoManager sUm(16);
        const auto origId = sProj.getNotes().front().getId();
        pitchnet::ipc::EditContext liveCtx;
        liveCtx.resolveProject = [&]() -> Project* { return &sProj; };
        const double splitSec = static_cast<double>(framesToSeconds(kNoteFrames / 2));
        const auto splitVar = parseJsonOrFail(
            "{\"ops\":[{\"type\":\"split_at\",\"ids\":[" + std::to_string(origId) +
            "],\"value\":" + std::to_string(splitSec) + "}]}");
        const auto splitRes = pitchnet::ipc::NoteEditEngine::applyEditBatch(sProj, &sUm, splitVar, liveCtx);
        CHECK(splitRes.statusCode == 200);
        CHECK(sProj.getNotes().size() == 2);
        const auto secondId = sProj.getNotes().back().getId();
        CHECK(sProj.removeNoteById(origId));
        CHECK(sUm.canUndo());
        sUm.undo();
        CHECK(sProj.findNoteById(secondId) != nullptr);
    }

    // 16c. Deferred initial publish, suppressed start(), and off-message-thread start()
    {
        MockBridgeHost suppressedHost("Suppressed Stub", 48000.0);
        suppressedHost.publishDescriptor = false;
        suppressedHost.instanceRole = "ara_playback_stub";
        pitchnet::ipc::HttpControlBridge suppressedBridge(suppressedHost, tempDir, /*deferInitialDescriptorPublish=*/true);
        CHECK(suppressedBridge.start());
        CHECK(!suppressedBridge.getDescriptorFile().existsAsFile());
        juce::MessageManager::getInstance()->runDispatchLoopUntil(30);
        CHECK(!suppressedBridge.getDescriptorFile().existsAsFile());
        suppressedBridge.stop();

        MockBridgeHost deferredHost("Deferred Track", 48000.0);
        deferredHost.project = std::make_unique<Project>();
        populateTestProject(*deferredHost.project, {60.0f, 64.0f});
        pitchnet::ipc::HttpControlBridge deferredBridge(deferredHost, tempDir, /*deferInitialDescriptorPublish=*/true);
        CHECK(deferredBridge.start());
        CHECK(!deferredBridge.getDescriptorFile().existsAsFile());
        runDispatchLoopUntilPredicate([&]() { return deferredBridge.getDescriptorFile().existsAsFile(); }, 5000);
        const auto deferredDesc = parseJsonOrFail(deferredBridge.getDescriptorFile().loadFileAsString().toStdString());
        CHECK(static_cast<bool>(deferredDesc.getProperty("has_project", false)) == true);
        CHECK(static_cast<int>(deferredDesc.getProperty("note_count", 0)) == 2);
        deferredBridge.stop();
        CHECK(!deferredBridge.getDescriptorFile().existsAsFile());

        MockBridgeHost offThreadHost("Worker Start", 48000.0);
        offThreadHost.project = std::make_unique<Project>();
        populateTestProject(*offThreadHost.project, {62.0f});
        pitchnet::ipc::HttpControlBridge offThreadBridge(offThreadHost, tempDir);
        std::atomic<bool> started{false};
        std::atomic<bool> existedImmediately{true};
        std::thread starter([&]() {
            const bool okStart = offThreadBridge.start();
            existedImmediately.store(!okStart || offThreadBridge.getDescriptorFile().existsAsFile());
            started.store(okStart);
        });
        runDispatchLoopUntilPredicate([&]() { return started.load(); }, 5000);
        starter.join();
        CHECK(!existedImmediately.load());
        runDispatchLoopUntilPredicate([&]() { return offThreadBridge.getDescriptorFile().existsAsFile(); }, 5000);
        const auto offDesc = parseJsonOrFail(offThreadBridge.getDescriptorFile().loadFileAsString().toStdString());
        CHECK(static_cast<bool>(offDesc.getProperty("has_project", false)) == true);
        CHECK(static_cast<int>(offDesc.getProperty("note_count", 0)) == 1);
        offThreadBridge.stop();
        CHECK(!offThreadBridge.getDescriptorFile().existsAsFile());
    }

    // 16d. M7/M12: Off-message-thread destruction with rapid refreshDescriptorAsync()
    for (int iter = 0; iter < 10; ++iter)
    {
        MockBridgeHost workerHost("Worker Destroy", 48000.0);
        workerHost.project = std::make_unique<Project>();
        populateTestProject(*workerHost.project, {64.0f});
        auto workerBridge = std::make_unique<pitchnet::ipc::HttpControlBridge>(workerHost, tempDir);
        CHECK(workerBridge->start());
        const auto workerDescFile = workerBridge->getDescriptorFile();

        std::atomic<bool> destroyed{false};
        std::thread destroyer([&]() {
            for (int j = 0; j < 25; ++j)
                workerBridge->refreshDescriptorAsync();
            workerBridge.reset();
            destroyed.store(true);
        });
        runDispatchLoopUntilPredicate([&]() { return destroyed.load(); }, 10000);
        destroyer.join();
        juce::MessageManager::getInstance()->runDispatchLoopUntil(5);
        CHECK(!workerDescFile.existsAsFile());
    }

#if !JUCE_WINDOWS
    // 17. M2: Group/world-writable descriptor directory and POSIX symlinks must be rejected
    {
        const auto unsafeDir = tempDir.getChildFile("world_writable");
        unsafeDir.createDirectory();
        CHECK(::chmod(unsafeDir.getFullPathName().toRawUTF8(), 0777) == 0);
        pitchnet::ipc::HttpControlBridge unsafeBridge(host, unsafeDir);
        CHECK(unsafeBridge.start());
        CHECK(!unsafeBridge.getDescriptorFile().existsAsFile());
        unsafeBridge.stop();

        const auto realDir = tempDir.getChildFile("real_safe");
        realDir.createDirectory();
        CHECK(::chmod(realDir.getFullPathName().toRawUTF8(), 0700) == 0);
        const auto sentinel = realDir.getChildFile("sentinel.json");
        CHECK(sentinel.replaceWithText("{\"keep\":\"me\"}", false, false, "\n"));

        const auto symlinkDir = tempDir.getChildFile("symlink_dir");
        CHECK(::symlink(realDir.getFullPathName().toRawUTF8(), symlinkDir.getFullPathName().toRawUTF8()) == 0);
        pitchnet::ipc::HttpControlBridge symlinkDirBridge(host, symlinkDir);
        CHECK(symlinkDirBridge.start());
        CHECK(realDir.findChildFiles(juce::File::findFiles, false, "*.json").size() == 1);
        symlinkDirBridge.stop();
        CHECK(sentinel.existsAsFile());

        const auto symDescDir = tempDir.getChildFile("sym_desc_dir");
        symDescDir.createDirectory();
        CHECK(::chmod(symDescDir.getFullPathName().toRawUTF8(), 0700) == 0);
        pitchnet::ipc::HttpControlBridge symDescBridge(host, symDescDir);
        CHECK(::symlink(sentinel.getFullPathName().toRawUTF8(),
                        symDescBridge.getDescriptorFile().getFullPathName().toRawUTF8()) == 0);
        CHECK(symDescBridge.start());
        CHECK(sentinel.loadFileAsString() == "{\"keep\":\"me\"}");
        symDescBridge.stop();
        CHECK(sentinel.existsAsFile());
        CHECK(sentinel.loadFileAsString() == "{\"keep\":\"me\"}");
    }
#endif

    tempDir.deleteRecursively();

    std::cout << "HttpControlBridgeTests passed!\n";
}

} // namespace

int main(int argc, char** argv)
{
    juce::ScopedJuceInitialiser_GUI juceInit;

    if (argc >= 2 && std::string(argv[1]) == "--serve")
    {
        bool withStub = false;
        juce::File dir = pitchnet::ipc::getDefaultInstancesDir();
        for (int i = 2; i < argc; ++i)
        {
            const std::string arg(argv[i]);
            if (arg == "--with-stub")
                withStub = true;
            else
                dir = juce::File(juce::String::fromUTF8(arg.c_str()));
        }
        runServeFixtureMode(dir, withStub);
        return 0;
    }

    runAutomatedSuite();
    return 0;
}
