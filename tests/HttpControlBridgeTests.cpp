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
constexpr int kTotalFrames = kNoteFrames * kNumNotes;

void populateTestProject(Project& project, const std::vector<float>& midiNotes)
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
    audio.timelineOffsetSeconds = 0.0;
    audio.melSpectrogram.assign(static_cast<size_t>(totalFrames), std::vector<float>(1, 0.0f));
    audio.voicedMask.assign(static_cast<size_t>(totalFrames), true);
    audio.breathSibilance.assign(static_cast<size_t>(totalFrames), breathsibilance::None);
    // Mark the last note's frames as breath/sibilant for detection coverage.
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

    Project* getActiveProject() override { return project.get(); }
    PitchUndoManager* getActiveUndoManager() override { return &undoManager; }

    void onProjectEdited(Project&, bool needsResynthesis) override
    {
        ++editNotifications;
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
    std::unique_ptr<Project> project;
    PitchUndoManager undoManager{100};
    int editNotifications = 0;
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

void runServeFixtureMode(const juce::File& instancesDir)
{
    MockBridgeHost leadHost("Lead Vox", 48000.0);
    leadHost.project = std::make_unique<Project>();
    populateTestProject(*leadHost.project, {67.22f, 69.15f, 71.0f, 72.0f}); // G4, A4, B4, C5 (breath)

    MockBridgeHost harmHost("Harmony High", 48000.0);
    harmHost.project = std::make_unique<Project>();
    populateTestProject(*harmHost.project, {67.0f, 69.0f, 71.0f, 72.0f});

    pitchnet::ipc::HttpControlBridge leadBridge(leadHost, instancesDir);
    pitchnet::ipc::HttpControlBridge harmBridge(harmHost, instancesDir);
    CHECK(leadBridge.start());
    CHECK(harmBridge.start());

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
}

void runAutomatedSuite()
{
    const auto tempDir = juce::File::getSpecialLocation(juce::File::tempDirectory)
                             .getChildFile("pitchnet_ipc_test_" + juce::Uuid().toDashedString());
    tempDir.createDirectory();

    MockBridgeHost host("Lead Vox", 48000.0);
    host.project = std::make_unique<Project>();
    // G4 (+25 cents), A4 (-20 cents), B4 (0 cents), C5 (marked breath)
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

            // 2. GET /state
            {
                auto res = cli.Get("/state");
                CHECK(res != nullptr);
                CHECK(res->status == 200);
                const auto state = parseJsonOrFail(res->body);
                CHECK(state.getProperty("track_name", "").toString() == "Lead Vox");
                CHECK(state.getProperty("key", "").toString() == "G");
                CHECK(state.getProperty("scale", "").toString() == "major");
                CHECK(std::abs(static_cast<double>(state.getProperty("bpm", 0.0)) - 124.0) < 0.01);
                CHECK(std::abs(static_cast<double>(state.getProperty("playhead_sec", -1.0)) - 2.5) < 0.01);
                CHECK(static_cast<int>(state.getProperty("region_count", 0)) == 1);
            }

            // 3. GET /notes
            std::vector<juce::int64> ids;
            {
                auto res = cli.Get("/notes");
                CHECK(res != nullptr);
                CHECK(res->status == 200);
                const auto notesVar = parseJsonOrFail(res->body);
                const auto* arr = notesVar.getArray();
                CHECK(arr != nullptr);
                CHECK(arr->size() == kNumNotes);

                const auto& n0 = arr->getReference(0);
                CHECK(static_cast<int>(n0.getProperty("midi_note", 0)) == 67);
                CHECK(std::abs(static_cast<double>(n0.getProperty("cents_offset", 0.0)) - 25.0) < 0.1);
                CHECK(std::abs(static_cast<double>(n0.getProperty("pitch_drift", 0.0)) - 1.0) < 0.01);
                CHECK(std::abs(static_cast<double>(n0.getProperty("vibrato_depth", 0.0)) - 1.0) < 0.01);
                CHECK(std::abs(static_cast<double>(n0.getProperty("formant_semitones", 1.0))) < 0.01);
                CHECK(std::abs(static_cast<double>(n0.getProperty("gain_db", 1.0))) < 0.01);
                CHECK(!static_cast<bool>(n0.getProperty("is_breath_or_sibilant", true)));

                const auto& n3 = arr->getReference(3);
                CHECK(static_cast<bool>(n3.getProperty("is_breath_or_sibilant", false)));

                for (const auto& item : *arr)
                    ids.push_back(static_cast<juce::int64>(item.getProperty("id", 0)));
            }

            auto invokeOnMessageThread = [](std::function<void()> fn) {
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
            };

            // 4. POST /notes/edit: batch move_pitch + scale_drift + shift_formant + set_gain + undo/redo
            {
                const std::string body =
                    "{\"ops\":["
                    "{\"type\":\"move_pitch\",\"ids\":[" + std::to_string(ids[0]) + "," + std::to_string(ids[1]) + "],\"value\":4.0},"
                    "{\"type\":\"scale_drift\",\"ids\":[" + std::to_string(ids[0]) + "],\"value\":0.4},"
                    "{\"type\":\"shift_formant\",\"ids\":[" + std::to_string(ids[0]) + "],\"value\":-2.5},"
                    "{\"type\":\"set_gain\",\"ids\":[" + std::to_string(ids[0]) + "],\"value\":-3.5}"
                    "]}";
                auto res = cli.Post("/notes/edit", body, "application/json");
                CHECK(res != nullptr);
                CHECK(res->status == 200);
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

                // Undo entire batch in ONE Cmd+Z step!
                invokeOnMessageThread([&]() {
                    CHECK(host.undoManager.canUndo());
                    host.undoManager.undo();
                });

                notesRes = cli.Get("/notes");
                CHECK(notesRes != nullptr && notesRes->status == 200);
                notesParsed = parseJsonOrFail(notesRes->body);
                arr = notesParsed.getArray();
                CHECK(arr != nullptr);
                CHECK(static_cast<int>(arr->getReference(0).getProperty("midi_note", 0)) == 67);
                CHECK(std::abs(static_cast<double>(arr->getReference(0).getProperty("pitch_drift", 0.0)) - 1.0) < 0.01);
                CHECK(std::abs(static_cast<double>(arr->getReference(0).getProperty("formant_semitones", 1.0))) < 0.01);
                CHECK(std::abs(static_cast<double>(arr->getReference(0).getProperty("gain_db", 1.0))) < 0.01);
                CHECK(static_cast<int>(arr->getReference(1).getProperty("midi_note", 0)) == 69);

                // Redo restores the batch
                invokeOnMessageThread([&]() {
                    CHECK(host.undoManager.canRedo());
                    host.undoManager.redo();
                    host.undoManager.undo();
                });
            }

            // 5. POST /notes/edit: split_at + merge_ids + undo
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
                CHECK(leftId == ids[0]);
                CHECK(rightId != ids[0]);

                // Merge them back
                const std::string mergeBody =
                    "{\"ops\":[{\"type\":\"merge_ids\",\"ids\":[" + std::to_string(leftId) + "," + std::to_string(rightId) + "]}]}";
                auto mergeRes = cli.Post("/notes/edit", mergeBody, "application/json");
                CHECK(mergeRes != nullptr && mergeRes->status == 200);

                notesRes = cli.Get("/notes");
                CHECK(parseJsonOrFail(notesRes->body).getArray()->size() == kNumNotes);

                // Undo merge -> 5 notes; undo split -> 4 notes
                invokeOnMessageThread([&]() {
                    host.undoManager.undo();
                    CHECK(host.project->getNotes().size() == static_cast<size_t>(kNumNotes + 1));
                    host.undoManager.undo();
                    CHECK(host.project->getNotes().size() == static_cast<size_t>(kNumNotes));
                });
            }

            // 6. Atomic rollback on partial invalid batch
            {
                const std::string badBatch =
                    "{\"ops\":["
                    "{\"type\":\"move_pitch\",\"ids\":[" + std::to_string(ids[2]) + "],\"value\":5.0},"
                    "{\"type\":\"move_pitch\",\"ids\":[999999],\"value\":2.0}"
                    "]}";
                auto res = cli.Post("/notes/edit", badBatch, "application/json");
                CHECK(res != nullptr && res->status == 400);

                auto notesRes = cli.Get("/notes");
                const auto notesParsed = parseJsonOrFail(notesRes->body);
                const auto* arr = notesParsed.getArray();
                CHECK(arr != nullptr);
                CHECK(static_cast<int>(arr->getReference(2).getProperty("midi_note", 0)) == 71); // Rolled back!
            }

            // 7. POST /notes/quantize + undo
            {
                const std::string quantBody =
                    "{\"note_ids\":[" + std::to_string(ids[0]) + "," + std::to_string(ids[1]) + "],"
                    "\"scale_pcs\":[7,9,11,0,2,4,6],\"center_pct\":80,\"drift_pct\":50}";
                auto res = cli.Post("/notes/quantize", quantBody, "application/json");
                CHECK(res != nullptr && res->status == 200);
                const auto ack = parseJsonOrFail(res->body);
                CHECK(static_cast<bool>(ack.getProperty("ok", false)));
                CHECK(static_cast<int>(ack.getProperty("notes_modified", 0)) == 2);

                auto notesRes = cli.Get("/notes");
                auto notesParsed = parseJsonOrFail(notesRes->body);
                const auto* arr = notesParsed.getArray();
                CHECK(arr != nullptr);
                // 67.25 snapped 80% toward 67.0 -> 67.05 (+5 cents)
                CHECK(static_cast<int>(arr->getReference(0).getProperty("midi_note", 0)) == 67);
                CHECK(std::abs(static_cast<double>(arr->getReference(0).getProperty("cents_offset", 0.0)) - 5.0) < 0.2);
                CHECK(std::abs(static_cast<double>(arr->getReference(0).getProperty("pitch_drift", 0.0)) - 0.5) < 0.01);
                // 68.80 snapped 80% toward 69.0 -> 68.96 (-4 cents)
                CHECK(static_cast<int>(arr->getReference(1).getProperty("midi_note", 0)) == 69);
                CHECK(std::abs(static_cast<double>(arr->getReference(1).getProperty("cents_offset", 0.0)) - (-4.0)) < 0.2);

                invokeOnMessageThread([&]() {
                    CHECK(host.undoManager.canUndo());
                    host.undoManager.undo();
                });

                notesRes = cli.Get("/notes");
                notesParsed = parseJsonOrFail(notesRes->body);
                arr = notesParsed.getArray();
                CHECK(arr != nullptr);
                CHECK(std::abs(static_cast<double>(arr->getReference(0).getProperty("cents_offset", 0.0)) - 25.0) < 0.2);
                CHECK(std::abs(static_cast<double>(arr->getReference(0).getProperty("pitch_drift", 0.0)) - 1.0) < 0.01);
            }

            // 8. POST /capture/regions + error validation
            {
                auto res = cli.Post("/capture/regions", "{\"start_sample\":0,\"end_sample\":480000}", "application/json");
                CHECK(res != nullptr && res->status == 200);
                const auto ack = parseJsonOrFail(res->body);
                CHECK(static_cast<bool>(ack.getProperty("ok", false)));
                CHECK(host.captureTriggerCount == 1);
                CHECK(host.lastCaptureStart == 0);
                CHECK(host.lastCaptureEnd == 480000);

                auto badRes = cli.Post("/capture/regions", "{\"start_sample\":100,\"end_sample\":50}", "application/json");
                CHECK(badRes != nullptr && badRes->status == 400);
            }

            // 9. Descriptor refresh on track rename
            {
                invokeOnMessageThread([&]() {
                    host.trackName = "Lead Vox Main";
                    bridge->refreshDescriptor();
                });
                const auto desc = parseJsonOrFail(descriptorFile.loadFileAsString().toStdString());
                CHECK(desc.getProperty("track_name", "").toString() == "Lead Vox Main");
            }

            // 10. 409 Conflict when no active project
            {
                invokeOnMessageThread([&]() { host.project.reset(); });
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

    // 11. Clean lifecycle teardown: stop server & remove descriptor file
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
