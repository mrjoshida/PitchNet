#include "../Source/IPC/httplib.h"
#include "../Source/Models/Project.h"
#include "../Source/Plugin/PluginProcessor.h"
#include "../Source/Utils/Constants.h"
#include "../Source/Utils/PitchCurveProcessor.h"
#include "TestAssert.h"

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace
{

constexpr int kNoteFrames = 40;

Project makeSyntheticProject()
{
    Project project;
    project.setName("Headless Vocal");
    project.setProjectKey(7, ScaleMode::Major);
    // Leave scaleMode at default ScaleMode::Chromatic UI grid toggle (M3 regression)
    project.setTimelineTempoBpm(120.0);

    const std::vector<float> midis = {67.20f, 69.00f, 71.00f};
    const int totalFrames = static_cast<int>(midis.size()) * kNoteFrames;
    for (size_t i = 0; i < midis.size(); ++i)
    {
        Note note(static_cast<int>(i) * kNoteFrames,
                  static_cast<int>(i + 1) * kNoteFrames,
                  midis[i]);
        note.setOriginalDeltaPitch(std::vector<float>(kNoteFrames, 0.0f));
        note.setDeltaPitch(note.getOriginalDeltaPitch());
        project.addNote(note);
    }

    auto& audio = project.getAudioData();
    audio.sampleRate = SAMPLE_RATE;
    audio.timelineOffsetSeconds = 0.0;
    audio.melSpectrogram.assign(static_cast<size_t>(totalFrames), std::vector<float>(1, 0.0f));
    audio.voicedMask.assign(static_cast<size_t>(totalFrames), true);
    audio.denseF0.resize(static_cast<size_t>(totalFrames));
    for (int i = 0; i < totalFrames; ++i)
        audio.denseF0[static_cast<size_t>(i)] =
            midiToFreq(midis[static_cast<size_t>(i / kNoteFrames)]);
    audio.f0 = audio.denseF0;
    audio.waveform.setSize(1, totalFrames * HOP_SIZE);
    for (int i = 0; i < audio.waveform.getNumSamples(); ++i)
        audio.waveform.setSample(0, i, 0.2f);
    audio.originalWaveform.makeCopyOf(audio.waveform);
    PitchCurveProcessor::rebuildCurvesFromSource(project, audio.denseF0);
    return project;
}

juce::var parseJson(const std::string& body)
{
    juce::var out;
    const auto res = juce::JSON::parse(juce::String::fromUTF8(body.data(), static_cast<int>(body.size())), out);
    CHECK(res.wasOk());
    return out;
}

} // namespace

int main()
{
    const auto tempDir = juce::File::getSpecialLocation(juce::File::tempDirectory)
                             .getChildFile("pitchnet_proc_ipc_test_" + juce::Uuid().toDashedString());
    tempDir.createDirectory();
    ::setenv("PITCHNET_IPC_DIR", tempDir.getFullPathName().toRawUTF8(), 1);

    juce::ScopedJuceInitialiser_GUI juceInit;

    juce::File descriptorFile;
    int port = 0;

    {
        PitchNetAudioProcessor processor;
        processor.prepareToPlay(48000.0, 512);
        juce::AudioProcessor::TrackProperties props;
        props.name = "Lead Vox Real";
        processor.updateTrackProperties(props);

        auto synthetic = makeSyntheticProject();
        processor.updateProjectStateFromEditor(synthetic);

        juce::MessageManager::getInstance()->runDispatchLoopUntil(50);

        const auto files = tempDir.findChildFiles(juce::File::findFiles, false, "*.json");
        CHECK(files.size() == 1);
        descriptorFile = files.getReference(0);
        const auto desc = parseJson(descriptorFile.loadFileAsString().toStdString());
        port = static_cast<int>(desc.getProperty("port", 0));
        CHECK(port > 0);
        CHECK(desc.getProperty("track_name", "").toString() == "Lead Vox Real");

        // Stress concurrent updateTrackProperties + prepareToPlay from worker thread alongside real HTTP mutations.
        std::atomic<bool> done{false};
        std::atomic<bool> ok{false};
        std::string err;

        std::thread propThread([&]() {
            for (int i = 0; i < 40; ++i)
            {
                juce::AudioProcessor::TrackProperties p;
                p.name = (i % 2 == 0) ? "Lead Vox A" : "Lead Vox B";
                processor.updateTrackProperties(p);
                std::this_thread::yield();
            }
        });

        std::thread httpThread([&]() {
            try
            {
                httplib::Client cli("127.0.0.1", port);
                cli.set_connection_timeout(5, 0);
                cli.set_read_timeout(5, 0);

                auto stateRes = cli.Get("/state");
                CHECK(stateRes != nullptr && stateRes->status == 200);
                const auto stateParsed = parseJson(stateRes->body);
                CHECK(stateParsed.getProperty("key", "").toString() == "G");
                CHECK(stateParsed.getProperty("scale", "").toString() == "major");

                auto notesRes = cli.Get("/notes");
                CHECK(notesRes != nullptr && notesRes->status == 200);
                const auto parsedNotes = parseJson(notesRes->body);
                const auto* arr = parsedNotes.getArray();
                CHECK(arr != nullptr && arr->size() == 3);
                const auto id0 = static_cast<juce::int64>(arr->getReference(0).getProperty("id", 0));

                // Headless POST /notes/edit (directly exercises Finding #1 UAF fix!)
                const std::string editBody =
                    "{\"ops\":["
                    "{\"type\":\"move_pitch\",\"ids\":[" + std::to_string(id0) + "],\"value\":2.0},"
                    "{\"type\":\"scale_drift\",\"ids\":[" + std::to_string(id0) + "],\"value\":0.5},"
                    "{\"type\":\"shift_formant\",\"ids\":[" + std::to_string(id0) + "],\"value\":-1.0},"
                    "{\"type\":\"set_gain\",\"ids\":[" + std::to_string(id0) + "],\"value\":-2.0}"
                    "]}";
                auto editRes = cli.Post("/notes/edit", editBody, "application/json");
                CHECK(editRes != nullptr && editRes->status == 200);

                // Headless POST /notes/quantize (directly exercises post-redo macroPitchCenter UAF fix!)
                const std::string qBody =
                    "{\"note_ids\":[" + std::to_string(id0) + "],\"scale_pcs\":[7,9,11,0,2,4,6],\"center_pct\":100,\"drift_pct\":40}";
                auto qRes = cli.Post("/notes/quantize", qBody, "application/json");
                CHECK(qRes != nullptr && qRes->status == 200);

                // Verify live readback
                auto afterRes = cli.Get("/notes");
                CHECK(afterRes != nullptr && afterRes->status == 200);
                const auto afterParsed = parseJson(afterRes->body);
                CHECK(std::abs(static_cast<double>(afterParsed.getArray()->getReference(0).getProperty("pitch_drift", 0.0)) - 0.6) < 0.02);

                // Headless split + merge
                const double splitSec = static_cast<double>(framesToSeconds(kNoteFrames / 2));
                auto splitRes = cli.Post(
                    "/notes/edit",
                    "{\"ops\":[{\"type\":\"split_at\",\"ids\":[" + std::to_string(id0) + "],\"value\":" + std::to_string(splitSec) + "}]}",
                    "application/json");
                CHECK(splitRes != nullptr && splitRes->status == 200);

                auto splitNotesRes = cli.Get("/notes");
                const auto splitParsed = parseJson(splitNotesRes->body);
                CHECK(splitParsed.getArray()->size() == 4);

                ok.store(true);
            }
            catch (const std::exception& e)
            {
                err = e.what();
            }
            done.store(true);
        });

        while (!done.load())
            juce::MessageManager::getInstance()->runDispatchLoopUntil(10);

        propThread.join();
        httpThread.join();

        if (!err.empty())
            std::cerr << "ProcessorIpcTests HTTP error: " << err << "\n";
        CHECK(ok.load());

        // H1: Unhydrated project shell (empty melSpectrogram) must reject edits with 409
        // without wiping audioData.f0.
        auto unhydrated = makeSyntheticProject();
        unhydrated.getAudioData().melSpectrogram.clear();
        const auto savedF0Size = unhydrated.getAudioData().f0.size();
        CHECK(savedF0Size > 0);
        processor.updateProjectStateFromEditor(unhydrated);

        std::atomic<bool> unhydDone{false};
        std::atomic<bool> unhydOk{false};
        std::thread unhydThread([&]() {
            httplib::Client cli("127.0.0.1", port);
            cli.set_connection_timeout(5, 0);
            cli.set_read_timeout(5, 0);
            auto editRes = cli.Post(
                "/notes/edit",
                "{\"ops\":[{\"type\":\"move_pitch\",\"ids\":[1],\"value\":2.0}]}",
                "application/json");
            auto quantRes = cli.Post("/notes/quantize", "{\"center_pct\":100}", "application/json");
            unhydOk.store(editRes != nullptr && editRes->status == 409 &&
                          quantRes != nullptr && quantRes->status == 409);
            unhydDone.store(true);
        });
        while (!unhydDone.load())
            juce::MessageManager::getInstance()->runDispatchLoopUntil(10);
        unhydThread.join();
        CHECK(unhydOk.load());
        const auto* preserved = processor.projectForPersistentState();
        CHECK(preserved != nullptr && preserved->getAudioData().f0.size() == savedF0Size);

        juce::MessageManager::getInstance()->runDispatchLoopUntil(30);
    }

    // Destructor must remove the descriptor file cleanly.
    CHECK(!descriptorFile.existsAsFile());
    tempDir.deleteRecursively();

    std::cout << "ProcessorIpcTests passed!\n";
    return 0;
}
