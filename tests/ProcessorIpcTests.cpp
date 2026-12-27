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
#if JUCE_WINDOWS
    ::_putenv_s("PITCHNET_IPC_DIR", tempDir.getFullPathName().toRawUTF8());
#else
    ::setenv("PITCHNET_IPC_DIR", tempDir.getFullPathName().toRawUTF8(), 1);
#endif

    juce::ScopedJuceInitialiser_GUI juceInit;

    juce::File descriptorFile;
    int port = 0;

    {
        PitchNetAudioProcessor processor;
        processor.prepareToPlay(48000.0, 512);
        juce::AudioProcessor::TrackProperties props;
        props.name = "Lead Vox Real";
        processor.updateTrackProperties(props);

        juce::MessageManager::getInstance()->runDispatchLoopUntil(50);

        const auto filesBefore = tempDir.findChildFiles(juce::File::findFiles, false, "*.json");
        CHECK(filesBefore.size() == 1);
        descriptorFile = filesBefore.getReference(0);
        const auto descBefore = parseJson(descriptorFile.loadFileAsString().toStdString());
        port = static_cast<int>(descBefore.getProperty("port", 0));
        CHECK(port > 0);
        CHECK(descBefore.getProperty("track_name", "").toString() == "Lead Vox Real");
        CHECK(descBefore.getProperty("role", "").toString() == "primary");
        CHECK(static_cast<bool>(descBefore.getProperty("has_project", true)) == false);
        CHECK(static_cast<int>(descBefore.getProperty("note_count", -1)) == 0);

        {
            std::atomic<bool> preDone{false};
            std::atomic<bool> preOk{false};
            std::thread preThread([&]() {
                httplib::Client cli("127.0.0.1", port);
                cli.set_connection_timeout(5, 0);
                cli.set_read_timeout(5, 0);
                auto r = cli.Get("/state");
                if (r != nullptr && r->status == 200)
                {
                    const auto s = parseJson(r->body);
                    preOk.store(
                        static_cast<int>(s.getProperty("region_count", -1)) == 0 &&
                        static_cast<bool>(s.getProperty("has_project", true)) == false &&
                        static_cast<int>(s.getProperty("note_count", -1)) == 0 &&
                        s.getProperty("role", "").toString() == "primary");
                }
                preDone.store(true);
            });
            while (!preDone.load())
                juce::MessageManager::getInstance()->runDispatchLoopUntil(10);
            preThread.join();
            CHECK(preOk.load());
        }

        auto synthetic = makeSyntheticProject();
        processor.updateProjectStateFromEditor(synthetic);

        juce::MessageManager::getInstance()->runDispatchLoopUntil(50);

        const auto desc = parseJson(descriptorFile.loadFileAsString().toStdString());
        CHECK(static_cast<bool>(desc.getProperty("has_project", false)) == true);
        CHECK(static_cast<int>(desc.getProperty("note_count", 0)) == 3);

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

                // Headless undo & redo round-trip test via PitchNetAudioProcessor's UndoManager
                auto* um = processor.getUndoManager();
                CHECK(um != nullptr && um->canUndo());
                auto undoAndGetCount = [&]() -> int {
                    std::atomic<bool> doneUndo{false};
                    juce::MessageManager::callAsync([&]() {
                        um->undo();
                        doneUndo.store(true);
                    });
                    while (!doneUndo.load())
                        std::this_thread::yield();
                    auto r = cli.Get("/notes");
                    CHECK(r != nullptr && r->status == 200);
                    return parseJson(r->body).getArray()->size();
                };
                auto redoAndGetCount = [&]() -> int {
                    std::atomic<bool> doneRedo{false};
                    juce::MessageManager::callAsync([&]() {
                        um->redo();
                        doneRedo.store(true);
                    });
                    while (!doneRedo.load())
                        std::this_thread::yield();
                    auto r = cli.Get("/notes");
                    CHECK(r != nullptr && r->status == 200);
                    return parseJson(r->body).getArray()->size();
                };

                // Undo split -> back to 3 notes
                CHECK(undoAndGetCount() == 3);
                // Undo quantize + edit -> back to original midi/drift of note 0
                CHECK(undoAndGetCount() == 3);
                CHECK(undoAndGetCount() == 3);
                auto revertedRes = cli.Get("/notes");
                const auto revertedParsed = parseJson(revertedRes->body);
                CHECK(std::abs(static_cast<double>(revertedParsed.getArray()->getReference(0).getProperty("pitch_drift", 0.0)) - 1.0) < 0.02);
                const auto origMidi = static_cast<int>(revertedParsed.getArray()->getReference(0).getProperty("midi_note", 0));
                CHECK(origMidi == 67);

                // Redo edit -> midi shifted +2 (69), drift 0.5
                CHECK(redoAndGetCount() == 3);
                auto redoneRes = cli.Get("/notes");
                const auto redoneParsed = parseJson(redoneRes->body);
                CHECK(static_cast<int>(redoneParsed.getArray()->getReference(0).getProperty("midi_note", 0)) == 69);
                CHECK(std::abs(static_cast<double>(redoneParsed.getArray()->getReference(0).getProperty("pitch_drift", 0.0)) - 0.5) < 0.02);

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

        // Editor-open and headless-then-open undo/redo verification with real PitchNetAudioProcessorEditor.
        auto hydratedForEditor = makeSyntheticProject();
        processor.updateProjectStateFromEditor(hydratedForEditor);
        processor.getUndoManager()->clear();
        juce::MessageManager::getInstance()->runDispatchLoopUntil(40);

        {
            std::unique_ptr<juce::AudioProcessorEditor> editor(processor.createEditor());
            CHECK(editor != nullptr);
            juce::MessageManager::getInstance()->runDispatchLoopUntil(80);

            const auto descOpen = parseJson(descriptorFile.loadFileAsString().toStdString());
            CHECK(static_cast<bool>(descOpen.getProperty("has_editor", false)) == true);
            CHECK(static_cast<bool>(descOpen.getProperty("has_project", false)) == true);

            // Capture actual note ID 0 from /notes (Note::nextId is monotonic across projects).
            std::atomic<bool> edDone{false};
            std::atomic<bool> edOk{false};
            std::string edErr;
            std::thread edThread([&]() {
                try
                {
                    httplib::Client cli("127.0.0.1", port);
                    cli.set_connection_timeout(5, 0);
                    cli.set_read_timeout(5, 0);

                    auto n0 = cli.Get("/notes");
                    CHECK(n0 != nullptr && n0->status == 200);
                    const auto arr0 = parseJson(n0->body);
                    const auto id0 = static_cast<juce::int64>(arr0.getArray()->getReference(0).getProperty("id", 0));
                    const auto baseMidi = static_cast<int>(arr0.getArray()->getReference(0).getProperty("midi_note", 0));
                    CHECK(baseMidi == 67);

                    auto e1 = cli.Post(
                        "/notes/edit",
                        "{\"ops\":[{\"type\":\"move_pitch\",\"ids\":[" + std::to_string(id0) + "],\"value\":2.0}]}",
                        "application/json");
                    CHECK(e1 != nullptr && e1->status == 200);
                    auto n1 = cli.Get("/notes");
                    CHECK(static_cast<int>(parseJson(n1->body).getArray()->getReference(0).getProperty("midi_note", 0)) == 69);

                    auto runUm = [&](bool isRedo) {
                        std::atomic<bool> flag{false};
                        juce::MessageManager::callAsync([&]() {
                            if (isRedo)
                                processor.getUndoManager()->redo();
                            else
                                processor.getUndoManager()->undo();
                            flag.store(true);
                        });
                        while (!flag.load())
                            std::this_thread::yield();
                    };

                    runUm(false);
                    auto nUndo = cli.Get("/notes");
                    CHECK(static_cast<int>(parseJson(nUndo->body).getArray()->getReference(0).getProperty("midi_note", 0)) == 67);

                    runUm(true);
                    auto nRedo = cli.Get("/notes");
                    CHECK(static_cast<int>(parseJson(nRedo->body).getArray()->getReference(0).getProperty("midi_note", 0)) == 69);

                    edOk.store(true);
                }
                catch (const std::exception& e)
                {
                    edErr = e.what();
                }
                edDone.store(true);
            });
            while (!edDone.load())
                juce::MessageManager::getInstance()->runDispatchLoopUntil(10);
            edThread.join();
            if (!edErr.empty())
                std::cerr << "Editor-open IPC test error: " << edErr << "\n";
            CHECK(edOk.load());

            // Close editor -> headless edit +3.0st -> reopen editor -> undo reverts to 69
            editor.reset();
            juce::MessageManager::getInstance()->runDispatchLoopUntil(80);
            const auto descClosed = parseJson(descriptorFile.loadFileAsString().toStdString());
            CHECK(static_cast<bool>(descClosed.getProperty("has_editor", true)) == false);
            CHECK(static_cast<bool>(descClosed.getProperty("has_project", false)) == true);

            std::atomic<bool> hlDone{false};
            std::atomic<bool> hlOk{false};
            std::thread hlThread([&]() {
                httplib::Client cli("127.0.0.1", port);
                cli.set_connection_timeout(5, 0);
                cli.set_read_timeout(5, 0);
                auto n0 = cli.Get("/notes");
                const auto id0 = static_cast<juce::int64>(parseJson(n0->body).getArray()->getReference(0).getProperty("id", 0));
                auto e2 = cli.Post(
                    "/notes/edit",
                    "{\"ops\":[{\"type\":\"move_pitch\",\"ids\":[" + std::to_string(id0) + "],\"value\":3.0}]}",
                    "application/json");
                auto nAfter = cli.Get("/notes");
                hlOk.store(e2 != nullptr && e2->status == 200 &&
                           nAfter != nullptr && nAfter->status == 200 &&
                           static_cast<int>(parseJson(nAfter->body).getArray()->getReference(0).getProperty("midi_note", 0)) == 72);
                hlDone.store(true);
            });
            while (!hlDone.load())
                juce::MessageManager::getInstance()->runDispatchLoopUntil(10);
            hlThread.join();
            CHECK(hlOk.load());

            editor.reset(processor.createEditor());
            CHECK(editor != nullptr);
            juce::MessageManager::getInstance()->runDispatchLoopUntil(80);

            processor.getUndoManager()->undo();
            juce::MessageManager::getInstance()->runDispatchLoopUntil(30);

            std::atomic<bool> verifyDone{false};
            std::atomic<bool> verifyOk{false};
            std::thread verifyThread([&]() {
                httplib::Client cli("127.0.0.1", port);
                cli.set_connection_timeout(5, 0);
                cli.set_read_timeout(5, 0);
                auto nReverted = cli.Get("/notes");
                verifyOk.store(nReverted != nullptr && nReverted->status == 200 &&
                               static_cast<int>(parseJson(nReverted->body).getArray()->getReference(0).getProperty("midi_note", 0)) == 69);
                verifyDone.store(true);
            });
            while (!verifyDone.load())
                juce::MessageManager::getInstance()->runDispatchLoopUntil(10);
            verifyThread.join();
            CHECK(verifyOk.load());

            editor.reset();
            juce::MessageManager::getInstance()->runDispatchLoopUntil(30);
        }

        juce::MessageManager::getInstance()->runDispatchLoopUntil(30);
    }

    // Destructor must remove the descriptor file cleanly.
    CHECK(!descriptorFile.existsAsFile());
    tempDir.deleteRecursively();

    std::cout << "ProcessorIpcTests passed!\n";
    return 0;
}
