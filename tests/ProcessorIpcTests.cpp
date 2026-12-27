#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#endif

#include "../Source/IPC/httplib.h"
#include "../Source/Models/Project.h"
#include "../Source/Models/ProjectSerializer.h"
#include "../Source/Models/SharedNoteSummaryBus.h"
#include "../Source/Plugin/PluginProcessor.h"
#include "../Source/UI/MainComponent.h"
#include "../Source/Utils/Constants.h"
#include "../Source/Utils/PitchCurveProcessor.h"
#include "TestAssert.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <functional>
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

void waitOnMessageThread(const std::function<bool()>& pred, int timeoutMs = 10000)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    while (!pred())
    {
        CHECK(std::chrono::steady_clock::now() < deadline);
        juce::MessageManager::getInstance()->runDispatchLoopUntil(10);
    }
}

void waitFlagBounded(const std::atomic<bool>& flag, int timeoutMs = 10000)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    while (!flag.load())
    {
        CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
    }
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

        waitOnMessageThread([&]() {
            const auto files = tempDir.findChildFiles(juce::File::findFiles, false, "*.json");
            if (files.size() != 1)
                return false;
            const auto txt = files.getReference(0).loadFileAsString();
            juce::var parsed;
            return juce::JSON::parse(txt, parsed).wasOk() &&
                   parsed.getProperty("track_name", "").toString() == "Lead Vox Real";
        }, 5000);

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
            waitOnMessageThread([&]() { return preDone.load(); }, 10000);
            preThread.join();
            CHECK(preOk.load());
        }

        auto synthetic = makeSyntheticProject();
        processor.updateProjectStateFromEditor(synthetic);

        waitOnMessageThread([&]() {
            juce::var parsed;
            return juce::JSON::parse(descriptorFile.loadFileAsString(), parsed).wasOk() &&
                   static_cast<bool>(parsed.getProperty("has_project", false)) &&
                   static_cast<int>(parsed.getProperty("note_count", 0)) == 3;
        }, 5000);

        const auto desc = parseJson(descriptorFile.loadFileAsString().toStdString());
        CHECK(static_cast<bool>(desc.getProperty("has_project", false)) == true);
        CHECK(static_cast<int>(desc.getProperty("note_count", 0)) == 3);

        // Stress concurrent updateTrackProperties() from a worker thread alongside real HTTP mutations.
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
                    waitFlagBounded(doneUndo, 5000);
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
                    waitFlagBounded(doneRedo, 5000);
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

        waitOnMessageThread([&]() { return done.load(); }, 15000);

        propThread.join();
        httpThread.join();

        if (!err.empty())
            std::cerr << "ProcessorIpcTests HTTP error: " << err << "\n";
        CHECK(ok.load());

        // H1: Unhydrated project shell (empty melSpectrogram) must reject edits with 409
        // without wiping audioData.f0, and report has_project == false and note_count == 3.
        auto unhydrated = makeSyntheticProject();
        unhydrated.getAudioData().melSpectrogram.clear();
        const auto savedF0Size = unhydrated.getAudioData().f0.size();
        CHECK(savedF0Size > 0);
        processor.updateProjectStateFromEditor(unhydrated);

        waitOnMessageThread([&]() {
            juce::var parsed;
            return juce::JSON::parse(descriptorFile.loadFileAsString(), parsed).wasOk() &&
                   !static_cast<bool>(parsed.getProperty("has_project", true));
        }, 5000);
        const auto unhydDesc = parseJson(descriptorFile.loadFileAsString().toStdString());
        CHECK(static_cast<bool>(unhydDesc.getProperty("has_project", true)) == false);

        std::atomic<bool> unhydDone{false};
        std::atomic<bool> unhydOk{false};
        std::thread unhydThread([&]() {
            httplib::Client cli("127.0.0.1", port);
            cli.set_connection_timeout(5, 0);
            cli.set_read_timeout(5, 0);
            auto stateRes = cli.Get("/state");
            auto notesRes = cli.Get("/notes");
            if (stateRes == nullptr || stateRes->status != 200 ||
                notesRes == nullptr || notesRes->status != 200)
            {
                unhydDone.store(true);
                return;
            }
            const auto st = parseJson(stateRes->body);
            const auto nt = parseJson(notesRes->body);
            const auto* ntArr = nt.getArray();
            if (ntArr == nullptr || ntArr->size() == 0)
            {
                unhydDone.store(true);
                return;
            }
            const auto realNoteId = static_cast<juce::int64>(ntArr->getReference(0).getProperty("id", 0));
            auto editRes = cli.Post(
                "/notes/edit",
                "{\"ops\":[{\"type\":\"move_pitch\",\"ids\":[" + std::to_string(realNoteId) + "],\"value\":2.0}]}",
                "application/json");
            auto quantRes = cli.Post("/notes/quantize", "{\"center_pct\":100}", "application/json");
            unhydOk.store(static_cast<bool>(st.getProperty("has_project", true)) == false &&
                          static_cast<int>(st.getProperty("note_count", -1)) == 3 &&
                          editRes != nullptr && editRes->status == 409 &&
                          quantRes != nullptr && quantRes->status == 409);
            unhydDone.store(true);
        });
        waitOnMessageThread([&]() { return unhydDone.load(); }, 10000);
        unhydThread.join();
        CHECK(unhydOk.load());
        const auto* preserved = processor.projectForPersistentState();
        CHECK(preserved != nullptr && preserved->getAudioData().f0.size() == savedF0Size);

        // Editor-open and headless-then-open undo/redo verification with real PitchNetAudioProcessorEditor.
        auto hydratedForEditor = makeSyntheticProject();
        processor.updateProjectStateFromEditor(hydratedForEditor);
        processor.getUndoManager()->clear();
        waitOnMessageThread([&]() {
            juce::var parsed;
            return juce::JSON::parse(descriptorFile.loadFileAsString(), parsed).wasOk() &&
                   static_cast<bool>(parsed.getProperty("has_project", false));
        }, 5000);

        {
            std::unique_ptr<juce::AudioProcessorEditor> editor(processor.createEditor());
            CHECK(editor != nullptr);
            waitOnMessageThread([&]() {
                juce::var parsed;
                return juce::JSON::parse(descriptorFile.loadFileAsString(), parsed).wasOk() &&
                       static_cast<bool>(parsed.getProperty("has_editor", false)) &&
                       static_cast<bool>(parsed.getProperty("has_project", false));
            }, 5000);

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
                        waitFlagBounded(flag, 5000);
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
            waitOnMessageThread([&]() { return edDone.load(); }, 10000);
            edThread.join();
            if (!edErr.empty())
                std::cerr << "Editor-open IPC test error: " << edErr << "\n";
            CHECK(edOk.load());

            // Close editor -> headless edit +3.0st -> reopen editor -> undo reverts to 69
            editor.reset();
            waitOnMessageThread([&]() {
                juce::var parsed;
                return juce::JSON::parse(descriptorFile.loadFileAsString(), parsed).wasOk() &&
                       !static_cast<bool>(parsed.getProperty("has_editor", true)) &&
                       static_cast<bool>(parsed.getProperty("has_project", false));
            }, 5000);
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
                    auto capOor = cli.Post(
                        "/capture/regions",
                        "{\"start_sample\":5000000,\"end_sample\":5001000}",
                        "application/json");
                    auto capTooBig = cli.Post(
                        "/capture/regions",
                        "{\"start_sample\":0,\"end_sample\":20000000}",
                        "application/json");
                    auto stAfterCap = cli.Get("/state");
                    const auto capRegionsVar = stAfterCap != nullptr
                        ? parseJson(stAfterCap->body).getProperty("capture_regions", juce::var())
                        : juce::var();
                    const auto* capRegionsArr = capRegionsVar.getArray();
                    auto nAfter = cli.Get("/notes");
                    hlOk.store(e2 != nullptr && e2->status == 200 &&
                               capOor != nullptr && capOor->status == 409 &&
                               capTooBig != nullptr && capTooBig->status == 409 &&
                               capRegionsArr != nullptr && capRegionsArr->size() == 0 &&
                               nAfter != nullptr && nAfter->status == 200 &&
                               static_cast<int>(parseJson(nAfter->body).getArray()->getReference(0).getProperty("midi_note", 0)) == 72);
                hlDone.store(true);
            });
            waitOnMessageThread([&]() { return hlDone.load(); }, 10000);
            hlThread.join();
            CHECK(hlOk.load());

            editor.reset(processor.createEditor());
            CHECK(editor != nullptr);
            waitOnMessageThread([&]() {
                juce::var parsed;
                return juce::JSON::parse(descriptorFile.loadFileAsString(), parsed).wasOk() &&
                       static_cast<bool>(parsed.getProperty("has_editor", false));
            }, 5000);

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
            waitOnMessageThread([&]() { return verifyDone.load(); }, 10000);
            verifyThread.join();
            CHECK(verifyOk.load());

            editor.reset();
            juce::MessageManager::getInstance()->runDispatchLoopUntil(30);
        }

        // C2 regression: closing editor with an empty-waveform project must clear realtimeProcessor.
        {
            std::unique_ptr<juce::AudioProcessorEditor> editor(processor.createEditor());
            CHECK(editor != nullptr);
            auto emptyProj = makeSyntheticProject();
            emptyProj.getAudioData().waveform.setSize(0, 0);
            emptyProj.getAudioData().originalWaveform.setSize(0, 0);
            processor.updateProjectStateFromEditor(emptyProj);
            if (auto* mc = processor.getMainComponent())
                mc->restoreProjectSnapshot(emptyProj);
            editor.reset();
            CHECK(!processor.getRealtimeProcessor().isReady());
        }

        juce::MessageManager::getInstance()->runDispatchLoopUntil(30);
    }

    // Destructor must remove the descriptor file cleanly.
    CHECK(!descriptorFile.existsAsFile());
    tempDir.deleteRecursively();

    // Verify RealtimePitchProcessor::setAudioSnapshot() output/SRC/clear,
    // concurrent HostSyncService seqlock snapshots, and monotonic edit epoch.
    {
        RealtimePitchProcessor rt;
        rt.prepareToPlay(48000.0, 256);
        juce::AudioBuffer<float> snap(1, 256);
        snap.clear();
        for (int i = 0; i < 256; ++i)
            snap.setSample(0, i, 0.25f);
        rt.setAudioSnapshot(snap, 48000);
        CHECK(rt.isReady());

        juce::AudioBuffer<float> inBuf(1, 64), outBuf(1, 64);
        inBuf.clear();
        outBuf.clear();
        juce::AudioPlayHead::PositionInfo playPos;
        playPos.setIsPlaying(true);
        playPos.setTimeInSamples(0);
        CHECK(rt.processBlock(inBuf, outBuf, &playPos));
        CHECK(std::abs(outBuf.getSample(0, 16) - 0.25f) < 0.001f);

        // 44.1k -> 48k SRC path + processBlock() sample output check (clear first to skip crossfade)
        rt.setProject(nullptr);
        juce::AudioBuffer<float> snap44(1, 441);
        snap44.clear();
        for (int i = 0; i < 441; ++i)
            snap44.setSample(0, i, 0.5f);
        rt.setAudioSnapshot(snap44, 44100);
        rt.waitForPendingUpdate();
        CHECK(rt.isReady());
        inBuf.clear();
        outBuf.clear();
        juce::AudioBuffer<float> in256(1, 256), out256(1, 256);
        in256.clear();
        out256.clear();
        CHECK(rt.processBlock(in256, out256, &playPos));
        CHECK(std::abs(out256.getSample(0, 200) - 0.5f) < 0.02f);

        // Clearing via setProject(nullptr) or invalid rate fails closed
        rt.setAudioSnapshot(snap, 0);
        CHECK(!rt.isReady());
        rt.setAudioSnapshot(snap, 48000);
        CHECK(rt.isReady());
        rt.setProject(nullptr);
        CHECK(!rt.isReady());

        // Concurrent HostSyncService seqlock stress: zero torn frames allowed
        HostSyncService sync;
        std::atomic<bool> writerDone{false};
        std::atomic<int> tornCount{0};
        std::thread writer([&]() {
            for (int i = 1; i <= 2000; ++i)
            {
                juce::AudioPlayHead::PositionInfo pos;
                pos.setBpm(100.0 + i);
                pos.setTimeSignature(juce::AudioPlayHead::TimeSignature{6, 8});
                pos.setTimeInSeconds(static_cast<double>(i) * 0.5);
                pos.setTimeInSamples(static_cast<juce::int64>(i) * 100);
                pos.setPpqPosition(static_cast<double>(i));
                pos.setPpqPositionOfLastBarStart(static_cast<double>(i - 1));
                pos.setBarCount(i);
                pos.setIsPlaying((i % 2) == 0);
                pos.setIsLooping((i % 2) == 1);
                pos.setLoopPoints(juce::AudioPlayHead::LoopPoints{static_cast<double>(i), static_cast<double>(i + 4)});
                sync.updateFromPositionInfo(pos, (i % 2 == 0) ? 48000.0 : 44100.0);
            }
            writerDone.store(true);
        });
        std::thread reader([&]() {
            while (!writerDone.load())
            {
                const auto s = sync.getCurrentState();
                if (!s.position.hasBarCount)
                    continue;
                const int i = s.position.barCount;
                const double expectedSr = (i % 2 == 0) ? 48000.0 : 44100.0;
                const auto expectedSamples =
                    static_cast<juce::int64>(static_cast<double>(i) * 0.5 * expectedSr);
                if (std::abs(s.tempo.bpm - (100.0 + i)) > 0.001 ||
                    std::abs(s.position.timeInSeconds - static_cast<double>(i) * 0.5) > 0.001 ||
                    s.position.timeInSamples != expectedSamples ||
                    std::abs(s.sampleRate - expectedSr) > 0.01 ||
                    s.transport.isPlaying != ((i % 2) == 0) ||
                    s.loop.isLoopEnabled != ((i % 2) == 1))
                {
                    tornCount.fetch_add(1);
                }
            }
        });
        writer.join();
        reader.join();
        CHECK(tornCount.load() == 0);

        const auto e1 = PitchNetAudioProcessor::nextAraEditEpoch();
        const auto e2 = PitchNetAudioProcessor::nextAraEditEpoch();
        CHECK(e2 > e1);
    }

    // Two-instance live ghost-note overlay E2E (Spec 2 + Spec 1 reference_tracks)
    {
        const auto ghostDir = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                  .getChildFile("pitchnet_ghost_ipc_" + juce::Uuid().toDashedString());
        ghostDir.createDirectory();

        struct EnvGuard
        {
            std::optional<std::string> previous;
            EnvGuard()
            {
                if (const char* cur = std::getenv("PITCHNET_IPC_DIR"))
                    previous = std::string(cur);
            }
            ~EnvGuard()
            {
#if JUCE_WINDOWS
                if (previous.has_value())
                    ::_putenv_s("PITCHNET_IPC_DIR", previous->c_str());
                else
                    ::_putenv_s("PITCHNET_IPC_DIR", "");
#else
                if (previous.has_value())
                    ::setenv("PITCHNET_IPC_DIR", previous->c_str(), 1);
                else
                    ::unsetenv("PITCHNET_IPC_DIR");
#endif
            }
        } envGuard;
#if JUCE_WINDOWS
        ::_putenv_s("PITCHNET_IPC_DIR", ghostDir.getFullPathName().toRawUTF8());
#else
        ::setenv("PITCHNET_IPC_DIR", ghostDir.getFullPathName().toRawUTF8(), 1);
#endif

        auto leadProc = std::make_unique<PitchNetAudioProcessor>();
        auto harmProc = std::make_unique<PitchNetAudioProcessor>();
        leadProc->prepareToPlay(48000.0, 512);
        harmProc->prepareToPlay(48000.0, 512);

        juce::AudioProcessor::TrackProperties leadProps;
        leadProps.name = "Lead Vox";
        leadProps.colourARGB = 0xFF4FD1E8u;
        leadProc->updateTrackProperties(leadProps);

        juce::AudioProcessor::TrackProperties harmProps;
        harmProps.name = "Harmony High";
        harmProps.colourARGB = 0xFFF59B6Eu;
        harmProc->updateTrackProperties(harmProps);

        auto leadProj = makeSyntheticProject();
        leadProj.setName("Lead Vox");
        leadProc->updateProjectStateFromEditor(leadProj);

        auto harmProj = makeSyntheticProject();
        harmProj.setName("Harmony High");
        harmProc->updateProjectStateFromEditor(harmProj);

        waitOnMessageThread([&]() {
            return ghostDir.findChildFiles(juce::File::findFiles, false, "*.json").size() == 2;
        }, 5000);

        const auto leadUuid = leadProc->getInstanceUuid();
        const auto harmUuid = harmProc->getInstanceUuid();
        CHECK(leadUuid != harmUuid);
        CHECK(pitchnet::ghost::SharedNoteSummaryBus::getInstance().getSiblingSnapshots(harmUuid).size() == 1);
        CHECK(pitchnet::ghost::SharedNoteSummaryBus::getInstance().getSiblingSnapshots(leadUuid).size() == 1);

        // No-op track property update does not bump revision; colour-only update preserves name and bumps bus revision by 1
        const auto leadRevBeforeNoOp =
            pitchnet::ghost::SharedNoteSummaryBus::getInstance().getSnapshot(leadUuid)->revision;
        leadProc->updateTrackProperties(leadProps);
        juce::MessageManager::getInstance()->runDispatchLoopUntil(15);
        CHECK(pitchnet::ghost::SharedNoteSummaryBus::getInstance().getSnapshot(leadUuid)->revision ==
              leadRevBeforeNoOp);
        const auto busRevBeforeColour =
            pitchnet::ghost::SharedNoteSummaryBus::getInstance().getRevision();
        juce::AudioProcessor::TrackProperties colourOnly;
        colourOnly.colourARGB = 0xFF5CE0A8u;
        leadProc->updateTrackProperties(colourOnly);
        juce::MessageManager::getInstance()->runDispatchLoopUntil(15);
        const auto afterColourSnap =
            pitchnet::ghost::SharedNoteSummaryBus::getInstance().getSnapshot(leadUuid);
        CHECK(afterColourSnap != nullptr);
        CHECK(afterColourSnap->trackName == "Lead Vox");
        CHECK(afterColourSnap->revision == busRevBeforeColour + 1);

        // Headless setStateInformation round-trip republishes ghost summary automatically
        juce::MemoryBlock savedLeadState;
        leadProc->getStateInformation(savedLeadState);
        leadProc->setStateInformation(savedLeadState.getData(), static_cast<int>(savedLeadState.getSize()));
        CHECK(pitchnet::ghost::SharedNoteSummaryBus::getInstance().getSnapshot(leadUuid) != nullptr);

        int leadPort = 0;
        int harmPort = 0;
        for (const auto& f : ghostDir.findChildFiles(juce::File::findFiles, false, "*.json"))
        {
            const auto d = parseJson(f.loadFileAsString().toStdString());
            const auto id = d.getProperty("uuid", "").toString();
            if (id == leadUuid)
                leadPort = static_cast<int>(d.getProperty("port", 0));
            else if (id == harmUuid)
                harmPort = static_cast<int>(d.getProperty("port", 0));
        }
        CHECK(leadPort > 0 && harmPort > 0);

        // Open Harmony High editor with pre-configured settings to verify PluginEditor wiring
        harmProc->setReferenceTrackSettings({leadUuid}, true);
        std::unique_ptr<juce::AudioProcessorEditor> harmEd(harmProc->createEditor());
        CHECK(harmEd != nullptr);
        auto* harmMain = dynamic_cast<MainComponent*>(harmProc->getMainComponent());
        CHECK(harmMain != nullptr);
        waitOnMessageThread([&]() {
            return harmMain->getPianoRollComponent().getGhostNoteSnapshots().size() == 1;
        }, 5000);
        CHECK(harmMain->getPianoRollComponent().getShowGhostIntervalBadges());
        CHECK(harmMain->getPianoRollComponent().getGhostNoteSnapshots().size() == 1);
        const auto initialLeadRev =
            harmMain->getPianoRollComponent().getGhostNoteSnapshots()[0]->revision;
        const auto initialLeadMidi =
            harmMain->getPianoRollComponent().getGhostNoteSnapshots()[0]->notes[0].adjustedMidi;

        // Verify GET /state reference_tracks on both instances + live HTTP edits
        std::uint64_t leadRevAfter = 0;
        std::uint64_t harmRevAfter = 0;
        std::atomic<bool> twoDone{false};
        std::atomic<bool> twoOk{false};
        std::string twoErr;
        std::thread twoThread([&]() {
            httplib::Client leadCli("127.0.0.1", leadPort);
            httplib::Client harmCli("127.0.0.1", harmPort);
            leadCli.set_connection_timeout(5, 0);
            harmCli.set_connection_timeout(5, 0);

            auto ls = leadCli.Get("/state");
            auto hs = harmCli.Get("/state");
            if (ls == nullptr || hs == nullptr || ls->status != 200 || hs->status != 200)
            {
                twoErr = "GET /state failed";
                twoDone.store(true);
                return;
            }
            const auto lsJson = parseJson(ls->body);
            const auto hsJson = parseJson(hs->body);
            const auto lRefsVar = lsJson.getProperty("reference_tracks", juce::var());
            const auto hRefsVar = hsJson.getProperty("reference_tracks", juce::var());
            const auto* lRefs = lRefsVar.getArray();
            const auto* hRefs = hRefsVar.getArray();
            if (lRefs == nullptr || hRefs == nullptr || lRefs->size() != 1 || hRefs->size() != 1)
            {
                twoErr = "reference_tracks size mismatch: l=" + std::to_string(lRefs ? lRefs->size() : -1) +
                         " h=" + std::to_string(hRefs ? hRefs->size() : -1);
                twoDone.store(true);
                return;
            }
            if (lRefs->getReference(0).getProperty("uuid", "").toString() != harmUuid ||
                hRefs->getReference(0).getProperty("uuid", "").toString() != leadUuid)
            {
                twoErr = "reference_tracks uuid mismatch";
                twoDone.store(true);
                return;
            }

            const auto ln = leadCli.Get("/notes");
            const auto hn = harmCli.Get("/notes");
            if (ln == nullptr || hn == nullptr || ln->status != 200 || hn->status != 200)
            {
                twoErr = "GET /notes failed";
                twoDone.store(true);
                return;
            }
            const auto lnVar = parseJson(ln->body);
            const auto hnVar = parseJson(hn->body);
            const auto* lnArr = lnVar.getArray();
            const auto* hnArr = hnVar.getArray();
            if (lnArr == nullptr || lnArr->isEmpty() || hnArr == nullptr || hnArr->isEmpty())
            {
                twoErr = "GET /notes empty";
                twoDone.store(true);
                return;
            }
            const auto leadId0 = static_cast<juce::int64>(lnArr->getReference(0).getProperty("id", 0));
            const auto harmId0 = static_cast<juce::int64>(hnArr->getReference(0).getProperty("id", 0));

            auto he = harmCli.Post(
                "/notes/edit",
                "{\"ops\":[{\"type\":\"move_pitch\",\"ids\":[" + std::to_string(harmId0) + "],\"value\":4.0}]}",
                "application/json");
            auto le = leadCli.Post(
                "/notes/edit",
                "{\"ops\":[{\"type\":\"move_pitch\",\"ids\":[" + std::to_string(leadId0) + "],\"value\":2.0}]}",
                "application/json");
            if (he == nullptr || le == nullptr || he->status != 200 || le->status != 200)
            {
                twoErr = "POST /notes/edit failed: he=" + std::to_string(he ? he->status : -1) +
                         " le=" + std::to_string(le ? le->status : -1);
                twoDone.store(true);
                return;
            }

            auto ls2 = leadCli.Get("/state");
            auto hs2 = harmCli.Get("/state");
            if (ls2 == nullptr || hs2 == nullptr || ls2->status != 200 || hs2->status != 200)
            {
                twoErr = "second GET /state failed";
                twoDone.store(true);
                return;
            }
            const auto ls2Var = parseJson(ls2->body);
            const auto hs2Var = parseJson(hs2->body);
            const auto lRefs2Var = ls2Var.getProperty("reference_tracks", juce::var());
            const auto hRefs2Var = hs2Var.getProperty("reference_tracks", juce::var());
            const auto* lRefs2 = lRefs2Var.getArray();
            const auto* hRefs2 = hRefs2Var.getArray();
            if (lRefs2 == nullptr || lRefs2->isEmpty() || hRefs2 == nullptr || hRefs2->isEmpty())
            {
                twoErr = "second reference_tracks empty";
                twoDone.store(true);
                return;
            }
            harmRevAfter = static_cast<std::uint64_t>(
                static_cast<juce::int64>(lRefs2->getReference(0).getProperty("revision", 0)));
            leadRevAfter = static_cast<std::uint64_t>(
                static_cast<juce::int64>(hRefs2->getReference(0).getProperty("revision", 0)));

            if (!(harmRevAfter > 0 && leadRevAfter > initialLeadRev))
                twoErr = "rev check failed: harmRevAfter=" + std::to_string(harmRevAfter) +
                         " leadRevAfter=" + std::to_string(leadRevAfter) +
                         " initialLeadRev=" + std::to_string(initialLeadRev);
            twoOk.store(harmRevAfter > 0 && leadRevAfter > initialLeadRev);
            twoDone.store(true);
        });
        waitOnMessageThread([&]() { return twoDone.load(); }, 10000);
        twoThread.join();
        if (!twoOk.load())
            std::cerr << "twoThread detail: " << twoErr << "\n";
        CHECK(twoOk.load());

        // Harmony High's PianoRoll ghost snapshot updates live with Lead Vox's +2st shift
        waitOnMessageThread([&]() {
            const auto snaps = harmMain->getPianoRollComponent().getGhostNoteSnapshots();
            return snaps.size() == 1 && snaps[0]->revision == leadRevAfter;
        }, 5000);
        const auto updatedGhosts = harmMain->getPianoRollComponent().getGhostNoteSnapshots();
        CHECK(updatedGhosts.size() == 1);
        CHECK(updatedGhosts[0]->revision == leadRevAfter);
        CHECK(std::abs(updatedGhosts[0]->notes[0].adjustedMidi - (initialLeadMidi + 2.0f)) < 0.05f);

        // Undo on Lead Vox publishes reverted note pitch live back to Harmony High
        leadProc->getUndoManager()->undo();
        waitOnMessageThread([&]() {
            const auto snaps = harmMain->getPianoRollComponent().getGhostNoteSnapshots();
            return snaps.size() == 1 &&
                   std::abs(snaps[0]->notes[0].adjustedMidi - initialLeadMidi) < 0.05f;
        }, 5000);
        const auto undoneGhosts = harmMain->getPianoRollComponent().getGhostNoteSnapshots();
        CHECK(undoneGhosts.size() == 1);
        CHECK(std::abs(undoneGhosts[0]->notes[0].adjustedMidi - initialLeadMidi) < 0.05f);

        // Destroying Lead Vox removes it from SharedNoteSummaryBus and Harmony High's overlay immediately
        leadProc.reset();
        waitOnMessageThread([&]() {
            return pitchnet::ghost::SharedNoteSummaryBus::getInstance().getSiblingSnapshots(harmUuid).empty() &&
                   harmMain->getPianoRollComponent().getGhostNoteSnapshots().empty();
        }, 5000);
        CHECK(pitchnet::ghost::SharedNoteSummaryBus::getInstance().getSiblingSnapshots(harmUuid).empty());
        CHECK(harmMain->getPianoRollComponent().getGhostNoteSnapshots().empty());

        harmEd.reset();
        harmProc.reset();
        ghostDir.deleteRecursively();
    }

    // Spec 3 E2E: headless non-ARA multi-region capture, sparse playback, save/reload, and POST /capture/regions
    {
        struct MockPlayHead final : juce::AudioPlayHead
        {
            juce::int64 samplePos = 0;
            bool playing = false;
            double sr = 48000.0;
            juce::Optional<PositionInfo> getPosition() const override
            {
                PositionInfo info;
                info.setIsPlaying(playing);
                info.setTimeInSamples(samplePos);
                info.setTimeInSeconds(static_cast<double>(samplePos) / sr);
                info.setBpm(120.0);
                return info;
            }
        };

        struct EnvGuard
        {
            std::optional<std::string> prev;
            explicit EnvGuard(const juce::File& dir)
            {
                if (const char* cur = std::getenv("PITCHNET_IPC_DIR"))
                    prev = std::string(cur);
#if JUCE_WINDOWS
                ::_putenv_s("PITCHNET_IPC_DIR", dir.getFullPathName().toRawUTF8());
#else
                ::setenv("PITCHNET_IPC_DIR", dir.getFullPathName().toRawUTF8(), 1);
#endif
            }
            ~EnvGuard()
            {
#if JUCE_WINDOWS
                if (prev.has_value())
                    ::_putenv_s("PITCHNET_IPC_DIR", prev->c_str());
                else
                    ::_putenv_s("PITCHNET_IPC_DIR", "");
#else
                if (prev.has_value())
                    ::setenv("PITCHNET_IPC_DIR", prev->c_str(), 1);
                else
                    ::unsetenv("PITCHNET_IPC_DIR");
#endif
            }
        };

        const auto capDir = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                .getChildFile("pitchnet_spec3_ipc_" + juce::Uuid().toDashedString());
        capDir.createDirectory();
        EnvGuard envGuard(capDir);

        auto proc = std::make_unique<PitchNetAudioProcessor>();
        MockPlayHead playHead;
        proc->setPlayHead(&playHead);
        proc->prepareToPlay(48000.0, 512);
        juce::AudioProcessor::TrackProperties tp;
        tp.name = "Spec3 Bus";
        proc->updateTrackProperties(tp);

        waitOnMessageThread([&]() {
            return capDir.findChildFiles(juce::File::findFiles, false, "*.json").size() == 1;
        }, 5000);
        const auto descFile = capDir.findChildFiles(juce::File::findFiles, false, "*.json").getFirst();
        const int port = static_cast<int>(parseJson(descFile.loadFileAsString().toStdString()).getProperty("port", 0));
        CHECK(port > 0);

        auto postCapture = [&](juce::int64 s, juce::int64 e, int& outStatus, juce::String& outMode) {
            std::atomic<bool> done{false};
            std::thread t([&]() {
                httplib::Client cli("127.0.0.1", port);
                cli.set_connection_timeout(5, 0);
                cli.set_read_timeout(5, 0);
                const std::string body = "{\"start_sample\":" + std::to_string(s) +
                                         ",\"end_sample\":" + std::to_string(e) + "}";
                auto r = cli.Post("/capture/regions", body, "application/json");
                outStatus = r ? r->status : -1;
                if (r && r->status == 200)
                    outMode = parseJson(r->body).getProperty("mode", "").toString();
                done.store(true);
            });
            waitOnMessageThread([&]() { return done.load(); }, 10000);
            t.join();
        };

        auto pumpTransport = [&](juce::int64 start, juce::int64 end, float amp) {
            constexpr int kBlock = 512;
            juce::AudioBuffer<float> buf(2, kBlock);
            juce::MidiBuffer midi;
            playHead.playing = true;
            for (juce::int64 p = start; p < end; p += kBlock)
            {
                playHead.samplePos = p;
                for (int ch = 0; ch < 2; ++ch)
                    for (int i = 0; i < kBlock; ++i)
                        buf.setSample(ch, i, amp * std::sin(2.0f * 3.14159265f * 220.0f *
                                                             static_cast<float>(p + i) / 48000.0f));
                proc->processBlock(buf, midi);
            }
            playHead.playing = false;
            proc->processBlock(buf, midi);
        };

        // 1. Arm Region 1 [48000, 96000) and play [0, 120000)
        int status = 0;
        juce::String mode;
        postCapture(48000, 96000, status, mode);
        CHECK(status == 200 && mode == "capture_armed");
        pumpTransport(0, 120000, 0.3f);
        // Poll from one worker thread while the message thread dispatches without nesting.
        {
            std::atomic<bool> gotRegion1{false};
            std::atomic<bool> stopPoll{false};
            std::thread pollThread([&]() {
                httplib::Client cli("127.0.0.1", port);
                cli.set_connection_timeout(2, 0);
                cli.set_read_timeout(2, 0);
                while (!stopPoll.load(std::memory_order_acquire))
                {
                    auto st = cli.Get("/state");
                    if (st && st->status == 200)
                    {
                        const auto j = parseJson(st->body);
                        const auto crVar = j.getProperty("capture_regions", juce::var());
                        const auto* arr = crVar.getArray();
                        if (arr != nullptr && arr->size() == 1 &&
                            static_cast<juce::int64>(arr->getReference(0).getProperty("start_sample", -1)) == 48000 &&
                            static_cast<juce::int64>(arr->getReference(0).getProperty("end_sample", -1)) == 96000)
                        {
                            gotRegion1.store(true, std::memory_order_release);
                            return;
                        }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                }
            });
            waitOnMessageThread([&]() { return gotRegion1.load(std::memory_order_acquire); }, 5000);
            stopPoll.store(true, std::memory_order_release);
            pollThread.join();
            CHECK(gotRegion1.load());
        }

        // 2. Arm Region 2 [480000, 528000) and play [460000, 550000)
        postCapture(480000, 528000, status, mode);
        CHECK(status == 200 && mode == "capture_armed");
        pumpTransport(460000, 550000, 0.5f);

        std::atomic<int> regionCount{0};
        std::atomic<juce::int64> r1Start{-1}, r1End{-1}, r2Start{-1}, r2End{-1};
        {
            std::atomic<bool> gotTwo{false};
            std::atomic<bool> stopPoll{false};
            std::thread pollThread([&]() {
                httplib::Client cli("127.0.0.1", port);
                cli.set_connection_timeout(2, 0);
                cli.set_read_timeout(2, 0);
                while (!stopPoll.load(std::memory_order_acquire))
                {
                    auto st = cli.Get("/state");
                    if (st && st->status == 200)
                    {
                        const auto j = parseJson(st->body);
                        const int rc = static_cast<int>(j.getProperty("region_count", 0));
                        regionCount.store(rc, std::memory_order_release);
                        const auto crVar = j.getProperty("capture_regions", juce::var());
                        const auto* arr = crVar.getArray();
                        if (arr != nullptr && arr->size() == 2)
                        {
                            const auto s1 = static_cast<juce::int64>(arr->getReference(0).getProperty("start_sample", -1));
                            const auto e1 = static_cast<juce::int64>(arr->getReference(0).getProperty("end_sample", -1));
                            const auto s2 = static_cast<juce::int64>(arr->getReference(1).getProperty("start_sample", -1));
                            const auto e2 = static_cast<juce::int64>(arr->getReference(1).getProperty("end_sample", -1));
                            r1Start.store(s1, std::memory_order_release);
                            r1End.store(e1, std::memory_order_release);
                            r2Start.store(s2, std::memory_order_release);
                            r2End.store(e2, std::memory_order_release);
                            if (rc == 2 && s1 == 48000 && e1 == 96000 && s2 == 480000 && e2 == 528000)
                            {
                                gotTwo.store(true, std::memory_order_release);
                                return;
                            }
                        }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                }
            });
            waitOnMessageThread([&]() { return gotTwo.load(std::memory_order_acquire); }, 5000);
            stopPoll.store(true, std::memory_order_release);
            pollThread.join();
        }
        CHECK(regionCount.load() == 2);
        CHECK(r1Start.load() == 48000 && r1End.load() == 96000);
        CHECK(r2Start.load() == 480000 && r2End.load() == 528000);

        // 3. Verify sparse playback: dry passthrough in gap [200000, 200512), captured signal in Region 1 & Region 2
        {
            juce::AudioBuffer<float> buf(2, 512);
            juce::MidiBuffer midi;
            playHead.playing = true;
            playHead.samplePos = 200000;
            buf.clear();
            for (int i = 0; i < 512; ++i)
            {
                buf.setSample(0, i, 0.123f);
                buf.setSample(1, i, 0.123f);
            }
            proc->processBlock(buf, midi);
            CHECK(std::abs(buf.getSample(0, 256) - 0.123f) < 1e-5f);

            playHead.samplePos = 60000;
            buf.clear();
            proc->processBlock(buf, midi);
            CHECK(buf.getMagnitude(0, 512) > 0.15f);

            playHead.samplePos = 490000;
            buf.clear();
            proc->processBlock(buf, midi);
            CHECK(buf.getMagnitude(0, 512) > 0.25f);

            // Oversized host block (1024 > prepared 512) with +6 dB output gain keeps sparse playback
            // and applies outputGainDb uniformly to gaps.
            auto* gainParam = proc->getAPVTS().getParameter(PitchNetAudioProcessor::PARAM_OUTPUT_GAIN);
            CHECK(gainParam != nullptr);
            gainParam->setValueNotifyingHost(gainParam->convertTo0to1(6.0f));
            const float expectedGap = 0.1f * std::pow(10.0f, 6.0f / 20.0f);
            juce::AudioBuffer<float> bigBuf(2, 1024);
            playHead.samplePos = 200000;
            for (int ch = 0; ch < 2; ++ch)
                for (int i = 0; i < 1024; ++i)
                    bigBuf.setSample(ch, i, 0.1f);
            proc->processBlock(bigBuf, midi);
            CHECK(std::abs(bigBuf.getSample(0, 100) - expectedGap) < 0.01f);
            CHECK(std::abs(bigBuf.getSample(0, 900) - expectedGap) < 0.01f);

            playHead.samplePos = 490000;
            bigBuf.clear();
            proc->processBlock(bigBuf, midi);
            CHECK(bigBuf.getMagnitude(0, 512) > 0.5f);
            CHECK(bigBuf.getMagnitude(0, 512, 512) > 0.5f);
            gainParam->setValueNotifyingHost(gainParam->convertTo0to1(0.0f));

            // Negative pre-roll oversized block crossing into sample 0 advances chunk 1 offset (M5).
            playHead.samplePos = 48000 - 256;
            bigBuf.clear();
            proc->processBlock(bigBuf, midi);
            CHECK(bigBuf.getMagnitude(0, 512, 512) > 0.15f);
        }

        // 3b. Verify dryWet=50% across sparse region + gap and GET /notes shape.
        {
            auto* dwParam = proc->getAPVTS().getParameter(PitchNetAudioProcessor::PARAM_DRY_WET);
            CHECK(dwParam != nullptr);
            dwParam->setValueNotifyingHost(dwParam->convertTo0to1(50.0f));
            juce::AudioBuffer<float> buf(2, 512);
            juce::MidiBuffer midi;
            playHead.playing = true;
            playHead.samplePos = 490000;
            for (int ch = 0; ch < 2; ++ch)
                for (int i = 0; i < 512; ++i)
                    buf.setSample(ch, i, 0.0f);
            proc->processBlock(buf, midi);
            // 50% dry (0) + 50% wet (~0.5 amp) -> magnitude ~0.25 (half of dryWet=100%).
            const float mag50 = buf.getMagnitude(0, 512);
            CHECK(mag50 > 0.18f && mag50 < 0.32f);
            dwParam->setValueNotifyingHost(dwParam->convertTo0to1(100.0f));

            std::atomic<bool> notesOk{false};
            std::atomic<bool> notesDone{false};
            std::thread notesThread([&]() {
                httplib::Client cli("127.0.0.1", port);
                cli.set_connection_timeout(5, 0);
                cli.set_read_timeout(5, 0);
                auto res = cli.Get("/notes");
                if (res && res->status == 200)
                {
                    const auto parsedNotes = parseJson(res->body);
                    notesOk.store(parsedNotes.isArray());
                }
                notesDone.store(true);
            });
            waitOnMessageThread([&]() { return notesDone.load(); }, 5000);
            notesThread.join();
            CHECK(notesOk.load());
        }

        // 4. Re-trigger POST /capture/regions on existing Region 1 -> reanalysis_triggered
        postCapture(48000, 96000, status, mode);
        CHECK(status == 200 && mode == "reanalysis_triggered");

        // 5. Rejected startCaptureRange preserves valid state; setStateInformation() while armed disarms capture;
        //    upshifting 44.1kHz -> 48kHz with MAX_CAPTURE_SECONDS keeps capture armed (M4 + M6 + L10).
        CHECK(!proc->startCaptureRange(-1, 100));
        juce::MemoryBlock savedState;
        proc->getStateInformation(savedState);
        CHECK(proc->startCaptureRange(100000, 120000));
        CHECK(proc->isCaptureArmed());
        proc->setStateInformation(savedState.getData(), static_cast<int>(savedState.getSize()));
        CHECK(!proc->isCaptureArmed());

        proc->prepareToPlay(44100.0, 512);
        CHECK(proc->startCaptureRange(0, static_cast<std::int64_t>(44100) * 300));
        proc->prepareToPlay(48000.0, 512);
        CHECK(proc->isCaptureArmed());
        proc->stopCapture();

        // M4: upsampling a targeted range flush against 24h boundary keeps capture armed.
        const std::int64_t end24h44 = static_cast<std::int64_t>(std::llround(44100.0 * 3600.0 * 24.0));
        proc->prepareToPlay(44100.0, 512);
        CHECK(proc->startCaptureRange(end24h44 - 1, end24h44));
        proc->prepareToPlay(48000.0, 512);
        CHECK(proc->isCaptureArmed());
        proc->stopCapture();

        // H1: prepareToPlay(48000.0) mid-capture on message thread finalizes and resamples cleanly.
        {
            auto srProc = std::make_unique<PitchNetAudioProcessor>();
            MockPlayHead srPh;
            srProc->setPlayHead(&srPh);
            srProc->prepareToPlay(44100.0, 512);
            juce::AudioProcessor::TrackProperties srProps;
            srProps.name = "SR Change Bus";
            srProc->updateTrackProperties(srProps);
            waitOnMessageThread([&]() {
                return capDir.findChildFiles(juce::File::findFiles, false, "*.json").size() == 2;
            }, 5000);
            int srPort = 0;
            for (const auto& f : capDir.findChildFiles(juce::File::findFiles, false, "*.json"))
            {
                const auto j = parseJson(f.loadFileAsString().toStdString());
                if (j.getProperty("track_name", "").toString() == "SR Change Bus")
                    srPort = static_cast<int>(j.getProperty("port", 0));
            }
            CHECK(srPort > 0);
            CHECK(srProc->startCaptureRange(0, 4410));
            {
                juce::AudioBuffer<float> b(2, 512);
                juce::MidiBuffer m;
                b.clear();
                for (int ch = 0; ch < 2; ++ch)
                    for (int i = 0; i < 512; ++i)
                        b.setSample(ch, i, 0.25f);
                srPh.playing = true;
                srPh.samplePos = 0;
                srProc->processBlock(b, m);
            }
            srProc->prepareToPlay(48000.0, 512);
            CHECK(!srProc->isCaptureArmed());
            double reportedRegionRate = 0.0;
            int reportedRegions = 0;
            std::atomic<bool> srDone{false};
            std::thread srThread([&]() {
                httplib::Client cli("127.0.0.1", srPort);
                cli.set_connection_timeout(5, 0);
                cli.set_read_timeout(5, 0);
                auto st = cli.Get("/state");
                if (st && st->status == 200)
                {
                    const auto j = parseJson(st->body);
                    reportedRegions = static_cast<int>(j.getProperty("region_count", 0));
                    const auto crVar = j.getProperty("capture_regions", juce::var());
                    const auto* arr = crVar.getArray();
                    if (arr != nullptr && arr->size() == 1)
                        reportedRegionRate = static_cast<double>(arr->getReference(0).getProperty("sample_rate", 0.0));
                }
                srDone.store(true);
            });
            waitOnMessageThread([&]() { return srDone.load(); }, 5000);
            srThread.join();
            CHECK(reportedRegions == 1);
            CHECK(std::abs(reportedRegionRate - 48000.0) < 1.0);
        }

        // M6: kPendingCaptureTakeMagic trailer with NaN takeOffset or out-of-range takeRate is ignored safely.
        {
            juce::MemoryBlock badTakeState(savedState);
            {
                juce::MemoryOutputStream out(badTakeState, true);
                out.writeInt(static_cast<int>(0x504E544Bu)); // kPendingCaptureTakeMagic (PNTK)
                out.writeInt(1); // kPendingCaptureTakeVersion
                out.writeDouble(1.0); // invalid takeRate (< 8000)
                out.writeDouble(std::numeric_limits<double>::quiet_NaN()); // invalid takeOffset
                out.writeInt(1);
                out.writeInt(4);
                for (int i = 0; i < 4; ++i)
                    out.writeFloat(0.1f);
            }
            auto badTakeProc = std::make_unique<PitchNetAudioProcessor>();
            badTakeProc->prepareToPlay(48000.0, 512);
            badTakeProc->setStateInformation(badTakeState.getData(), static_cast<int>(badTakeState.getSize()));
            CHECK(!badTakeProc->isCaptureArmed());
        }

        // H2: sparse region at 14h (> INT_MAX samples @ 48 kHz) does not overflow or OOM on analysis request.
        {
            const std::int64_t offset14h = 14LL * 3600LL * 48000LL;
            CHECK(proc->startCaptureRange(offset14h, offset14h + 2048));
            pumpTransport(offset14h, offset14h + 2560, 0.3f);
            waitOnMessageThread([&]() { return !proc->isCaptureArmed(); }, 5000);
            juce::MessageManager::getInstance()->runDispatchLoopUntil(50);
            int h2Status = 0;
            juce::String h2Mode;
            postCapture(offset14h, offset14h + 2048, h2Status, h2Mode);
            CHECK(h2Status == 409);
            juce::MessageManager::getInstance()->runDispatchLoopUntil(50);
            CHECK(!proc->hasQueuedDirtyRegions());
        }

        // H3: headless superseding reanalyze/cancel preserves the prior analyzed project snapshot.
        {
            auto h3Proc = std::make_unique<PitchNetAudioProcessor>();
            h3Proc->prepareToPlay(44100.0, 512);
            auto h3Proj = makeSyntheticProject();
            h3Proc->updateProjectStateFromEditor(h3Proj);
            CHECK(h3Proc->projectForPersistentState() != nullptr);
            CHECK(h3Proc->projectForPersistentState()->getNotes().size() == 3);
            h3Proc->reanalyzeCapturedTimeline(h3Proj.getAnalysisMode());
            h3Proc->reanalyzeCapturedTimeline(h3Proj.getAnalysisMode());
            juce::MessageManager::getInstance()->runDispatchLoopUntil(50);
            // After superseding and pumping the message loop, previous snapshot must still be intact.
            CHECK(h3Proc->projectForPersistentState() != nullptr);
            CHECK(h3Proc->projectForPersistentState()->getNotes().size() == 3);
        }

        // H1 (Round 11): Complete state followed directly by startCaptureRange() does not strand region.
        {
            const std::int64_t rStart = 700000;
            const std::int64_t rEnd = 702048;
            CHECK(proc->startCaptureRange(rStart, rEnd));
            pumpTransport(rStart, rEnd + 512, 0.35f);
            // Immediately re-arm another range before the 30ms drain timer fires.
            CHECK(proc->startCaptureRange(800000, 802048));
            juce::MessageManager::getInstance()->runDispatchLoopUntil(50);
            proc->stopCapture();
            int foundCount = 0;
            std::atomic<bool> checkDone{false};
            std::thread checkThread([&]() {
                httplib::Client cli("127.0.0.1", port);
                cli.set_connection_timeout(2, 0);
                cli.set_read_timeout(2, 0);
                auto st = cli.Get("/state");
                if (st && st->status == 200)
                {
                    const auto j = parseJson(st->body);
                    const auto* arr = j.getProperty("capture_regions", juce::var()).getArray();
                    if (arr != nullptr)
                    {
                        for (const auto& item : *arr)
                        {
                            if (static_cast<juce::int64>(item.getProperty("start_sample", -1)) == rStart)
                                ++foundCount;
                        }
                    }
                }
                checkDone.store(true);
            });
            waitOnMessageThread([&]() { return checkDone.load(); }, 5000);
            checkThread.join();
            CHECK(foundCount == 1);
        }

        // Real negative pre-roll (-256) oversized block crossing sample 0 (M5 regression).
        CHECK(proc->startCaptureRange(0, 2048));
        pumpTransport(0, 2560, 0.4f);
        waitOnMessageThread([&]() { return !proc->isCaptureArmed(); }, 5000);
        juce::MessageManager::getInstance()->runDispatchLoopUntil(50);
        {
            juce::AudioBuffer<float> negBuf(2, 1024);
            juce::MidiBuffer negMidi;
            for (int ch = 0; ch < 2; ++ch)
                for (int i = 0; i < 1024; ++i)
                    negBuf.setSample(ch, i, i < 256 ? 0.111f : 0.0f);
            playHead.playing = true;
            playHead.samplePos = -256;
            proc->processBlock(negBuf, negMidi);
            CHECK(std::abs(negBuf.getSample(0, 100) - 0.111f) < 1e-5f);
            CHECK(std::abs(negBuf.getSample(1, 200) - 0.111f) < 1e-5f);
            CHECK(negBuf.getMagnitude(0, 512, 512) > 0.15f);
        }
        proc.reset();

        // 6. Existing non-ARA project fallback at 48 kHz keeps full project playback intact
        //    (does NOT populate sparse multiRegionCapture and silence outside the slice; H1).
        {
            auto fbProc = std::make_unique<PitchNetAudioProcessor>();
            MockPlayHead fbPlayHead;
            fbProc->setPlayHead(&fbPlayHead);
            fbProc->prepareToPlay(48000.0, 512);
            juce::AudioProcessor::TrackProperties fbProps;
            fbProps.name = "Fallback 48k";
            fbProc->updateTrackProperties(fbProps);
            auto fbProj = makeSyntheticProject(); // sampleRate = 44100
            fbProc->updateProjectStateFromEditor(fbProj);
            waitOnMessageThread([&]() {
                return capDir.findChildFiles(juce::File::findFiles, false, "*.json").size() == 1;
            }, 5000);
            const int fbPort = static_cast<int>(
                parseJson(capDir.findChildFiles(juce::File::findFiles, false, "*.json")
                              .getFirst().loadFileAsString().toStdString())
                    .getProperty("port", 0));
            CHECK(fbPort > 0);
            int fbStatus = 0;
            int fbOorStatus = 0;
            juce::String fbMode;
            int fbCaptureRegions = -1;
            std::atomic<bool> fbDone{false};
            std::thread fbThread([&]() {
                httplib::Client cli("127.0.0.1", fbPort);
                cli.set_connection_timeout(5, 0);
                cli.set_read_timeout(5, 0);
                auto oor = cli.Post("/capture/regions",
                                    "{\"start_sample\":5000000,\"end_sample\":5001000}",
                                    "application/json");
                fbOorStatus = oor ? oor->status : -1;
                auto r = cli.Post("/capture/regions",
                                  "{\"start_sample\":48000,\"end_sample\":64000}",
                                  "application/json");
                fbStatus = r ? r->status : -1;
                if (r && r->status == 200)
                    fbMode = parseJson(r->body).getProperty("mode", "").toString();
                auto st = cli.Get("/state");
                if (st && st->status == 200)
                {
                    const auto j = parseJson(st->body);
                    const auto crVar = j.getProperty("capture_regions", juce::var());
                    const auto* arr = crVar.getArray();
                    fbCaptureRegions = arr != nullptr ? arr->size() : 0;
                }
                fbDone.store(true);
            });
            waitOnMessageThread([&]() { return fbDone.load(); }, 10000);
            fbThread.join();
            CHECK(fbOorStatus == 409);
            CHECK(fbStatus == 200);
            CHECK(fbMode == "reanalysis_triggered");
            CHECK(fbCaptureRegions == 0);
            CHECK(!fbProc->isCaptureArmed());
        }

        auto reloaded = std::make_unique<PitchNetAudioProcessor>();
        MockPlayHead playHead2;
        reloaded->setPlayHead(&playHead2);
        reloaded->prepareToPlay(48000.0, 512);
        reloaded->setStateInformation(savedState.getData(), static_cast<int>(savedState.getSize()));

        waitOnMessageThread([&]() {
            return capDir.findChildFiles(juce::File::findFiles, false, "*.json").size() == 1;
        }, 5000);
        const auto descFile2 = capDir.findChildFiles(juce::File::findFiles, false, "*.json").getFirst();
        const int port2 = static_cast<int>(parseJson(descFile2.loadFileAsString().toStdString()).getProperty("port", 0));
        CHECK(port2 > 0);

        int reloadedCount = 0;
        std::atomic<bool> st2Done{false};
        std::thread st2Thread([&]() {
            httplib::Client cli("127.0.0.1", port2);
            cli.set_connection_timeout(5, 0);
            cli.set_read_timeout(5, 0);
            auto st = cli.Get("/state");
            if (st && st->status == 200)
                reloadedCount = static_cast<int>(parseJson(st->body).getProperty("region_count", 0));
            st2Done.store(true);
        });
        waitOnMessageThread([&]() { return st2Done.load(); }, 5000);
        st2Thread.join();
        CHECK(reloadedCount == 2);

        // Reloaded playback still serves Region 2 audio and passes dry through gap
        {
            juce::AudioBuffer<float> buf(2, 512);
            juce::MidiBuffer midi;
            playHead2.playing = true;
            playHead2.samplePos = 200000;
            for (int ch = 0; ch < 2; ++ch)
                for (int i = 0; i < 512; ++i)
                    buf.setSample(ch, i, -0.222f);
            reloaded->processBlock(buf, midi);
            CHECK(std::abs(buf.getSample(0, 256) - (-0.222f)) < 1e-5f);

            playHead2.samplePos = 490000;
            buf.clear();
            reloaded->processBlock(buf, midi);
            CHECK(buf.getMagnitude(0, 512) > 0.25f);
        }

        reloaded.reset();

        // Round 12 (M4, L11, L15):
        // - reanalyzeCapturedTimeline() is a no-op while capture is armed.
        // - POST /capture/regions at exact 300s host boundary succeeds.
        // - Off-thread legacy JSON setStateInformation() updates APVTS outside locks cleanly.
        {
            auto r12Proc = std::make_unique<PitchNetAudioProcessor>();
            MockPlayHead r12Ph;
            r12Proc->setPlayHead(&r12Ph);
            r12Proc->prepareToPlay(48000.0, 512);
            CHECK(r12Proc->startCaptureRange(0, 48000));
            CHECK(r12Proc->isCaptureArmed());
            r12Proc->reanalyzeCapturedTimeline(AnalysisModeState{});
            CHECK(r12Proc->isCaptureArmed());
            r12Proc->stopCapture();
            CHECK(!r12Proc->isCaptureArmed());

            waitOnMessageThread([&]() {
                return capDir.findChildFiles(juce::File::findFiles, false, "*.json").size() == 1;
            }, 5000);
            const auto r12Desc = capDir.findChildFiles(juce::File::findFiles, false, "*.json").getFirst();
            const int r12Port = static_cast<int>(parseJson(r12Desc.loadFileAsString().toStdString()).getProperty("port", 0));
            CHECK(r12Port > 0);
            int maxSpanStatus = 0;
            juce::String maxSpanMode;
            std::atomic<bool> maxSpanDone{false};
            std::thread maxSpanThread([&]() {
                httplib::Client cli("127.0.0.1", r12Port);
                cli.set_connection_timeout(5, 0);
                cli.set_read_timeout(5, 0);
                auto res = cli.Post("/capture/regions",
                                    "{\"start_sample\":0,\"end_sample\":14400000}",
                                    "application/json");
                maxSpanStatus = res ? res->status : -1;
                if (res && res->status == 200)
                    maxSpanMode = parseJson(res->body).getProperty("mode", "").toString();
                maxSpanDone.store(true);
            });
            waitOnMessageThread([&]() { return maxSpanDone.load(); }, 5000);
            maxSpanThread.join();
            CHECK(maxSpanStatus == 200);
            CHECK(maxSpanMode == "capture_armed");
            r12Proc->stopCapture();

            auto legacyProj = makeSyntheticProject();
            legacyProj.setGlobalPitchOffset(2.5f);
            legacyProj.setFormantShift(-1.5f);
            const auto legacyJson = juce::JSON::toString(ProjectSerializer::toJson(legacyProj), false).toStdString();
            std::atomic<bool> legacyDone{false};
            std::thread legacyThread([&]() {
                r12Proc->setStateInformation(legacyJson.data(), static_cast<int>(legacyJson.size()));
                legacyDone.store(true);
            });
            waitOnMessageThread([&]() { return legacyDone.load(); }, 5000);
            legacyThread.join();
            auto* pitchParam = r12Proc->getAPVTS().getParameter(PitchNetAudioProcessor::PARAM_PITCH_OFFSET);
            auto* formantParam = r12Proc->getAPVTS().getParameter(PitchNetAudioProcessor::PARAM_FORMANT_SHIFT);
            CHECK(pitchParam != nullptr && std::abs(pitchParam->convertFrom0to1(pitchParam->getValue()) - 2.5f) < 0.05f);
            CHECK(formantParam != nullptr && std::abs(formantParam->convertFrom0to1(formantParam->getValue()) - (-1.5f)) < 0.05f);

            // Round 13 (M7 + L13):
            // - Empty binary state (projectBytes == 0) clears snapshot/project -> region_count == 0.
            // - Duplicate PNTK trailers stop cleanly without corrupting processor state.
            {
                juce::MemoryBlock emptyState;
                {
                    juce::MemoryOutputStream out(emptyState, false);
                    out.writeInt(static_cast<int>(0x504E5053u)); // PNPS
                    out.writeInt(1);
                    out.writeInt64(0); // empty parametersXml
                    out.writeInt64(0); // projectBytes = 0
                }
                r12Proc->setStateInformation(emptyState.getData(),
                                             static_cast<int>(emptyState.getSize()));
                int emptyRegions = -1;
                std::atomic<bool> emptyDone{false};
                std::thread emptyThread([&]() {
                    httplib::Client cli("127.0.0.1", r12Port);
                    cli.set_connection_timeout(5, 0);
                    cli.set_read_timeout(5, 0);
                    auto st = cli.Get("/state");
                    if (st && st->status == 200)
                        emptyRegions = static_cast<int>(parseJson(st->body).getProperty("region_count", -1));
                    emptyDone.store(true);
                });
                waitOnMessageThread([&]() { return emptyDone.load(); }, 5000);
                emptyThread.join();
                CHECK(emptyRegions == 0);

                juce::MemoryBlock dupPntk;
                {
                    juce::MemoryOutputStream out(dupPntk, false);
                    out.writeInt(static_cast<int>(0x504E5053u));
                    out.writeInt(1);
                    out.writeInt64(0);
                    out.writeInt64(0);
                    for (int t = 0; t < 2; ++t)
                    {
                        out.writeInt(static_cast<int>(0x504E544Bu)); // PNTK
                        out.writeInt(1);
                        out.writeDouble(48000.0);
                        out.writeDouble(0.0);
                        out.writeInt(1);
                        out.writeInt(4);
                        for (int s = 0; s < 4; ++s)
                            out.writeFloat(0.1f * static_cast<float>(t + 1));
                    }
                }
                r12Proc->setStateInformation(dupPntk.getData(),
                                             static_cast<int>(dupPntk.getSize()));
                CHECK(!r12Proc->isCaptureArmed());

                // Round 14: off-thread empty PNPS while capture is armed disarms and clears region_count == 0.
                CHECK(r12Proc->startCaptureRange(0, 48000));
                CHECK(r12Proc->isCaptureArmed());
                std::atomic<bool> offEmptyDone{false};
                std::thread offEmptyThread([&]() {
                    r12Proc->setStateInformation(emptyState.getData(),
                                                 static_cast<int>(emptyState.getSize()));
                    offEmptyDone.store(true);
                });
                waitOnMessageThread([&]() { return offEmptyDone.load(); }, 5000);
                offEmptyThread.join();
                CHECK(!r12Proc->isCaptureArmed());
                int offEmptyRegions = -1;
                std::atomic<bool> offCheckDone{false};
                std::thread offCheckThread([&]() {
                    httplib::Client cli("127.0.0.1", r12Port);
                    cli.set_connection_timeout(5, 0);
                    cli.set_read_timeout(5, 0);
                    auto st = cli.Get("/state");
                    if (st && st->status == 200)
                        offEmptyRegions = static_cast<int>(parseJson(st->body).getProperty("region_count", -1));
                    offCheckDone.store(true);
                });
                waitOnMessageThread([&]() { return offCheckDone.load(); }, 5000);
                offCheckThread.join();
                CHECK(offEmptyRegions == 0);

                // Round 15 (M4):
                // - POST /capture/regions 300s + 1 sample (14400001 @ 48 kHz) is rejected.
                // - Duplicate PNMR trailer ignores the second trailer (retains only the first).
                int overSpanStatus = 0;
                std::atomic<bool> overSpanDone{false};
                std::thread overSpanThread([&]() {
                    httplib::Client cli("127.0.0.1", r12Port);
                    cli.set_connection_timeout(5, 0);
                    cli.set_read_timeout(5, 0);
                    auto res = cli.Post("/capture/regions",
                                        "{\"start_sample\":0,\"end_sample\":14400001}",
                                        "application/json");
                    overSpanStatus = res ? res->status : -1;
                    overSpanDone.store(true);
                });
                waitOnMessageThread([&]() { return overSpanDone.load(); }, 5000);
                overSpanThread.join();
                CHECK(overSpanStatus == 400 || overSpanStatus == 409);

                juce::MemoryBlock pnmr1, pnmr2;
                {
                    pitchnet::capture::MultiRegionCaptureManager m1;
                    CHECK(m1.prepare(48000.0, 1, 64, 10));
                    m1.armCapture();
                    juce::AudioBuffer<float> b1(1, 64);
                    b1.clear();
                    m1.processCaptureBlock(b1, true, 0);
                    m1.processCaptureBlock(b1, false);
                    CHECK(m1.finalizeCapture());
                    m1.drainCapturedChunks(nullptr);
                    juce::MemoryOutputStream o1(pnmr1, false);
                    CHECK(m1.serializeRegions(o1));

                    pitchnet::capture::MultiRegionCaptureManager m2;
                    CHECK(m2.prepare(48000.0, 1, 64, 10));
                    m2.armCapture();
                    m2.processCaptureBlock(b1, true, 1000);
                    m2.processCaptureBlock(b1, true, 1064);
                    m2.processCaptureBlock(b1, false);
                    CHECK(m2.finalizeCapture());
                    m2.drainCapturedChunks(nullptr);
                    juce::MemoryOutputStream o2(pnmr2, false);
                    CHECK(m2.serializeRegions(o2));
                }
                juce::MemoryBlock dupPnmrState;
                {
                    juce::MemoryOutputStream out(dupPnmrState, false);
                    out.writeInt(static_cast<int>(0x504E5053u));
                    out.writeInt(1);
                    out.writeInt64(0);
                    out.writeInt64(0);
                    out.write(pnmr1.getData(), pnmr1.getSize());
                    out.write(pnmr2.getData(), pnmr2.getSize());
                }
                r12Proc->setStateInformation(dupPnmrState.getData(),
                                             static_cast<int>(dupPnmrState.getSize()));
                int dupPnmrCount = -1;
                std::atomic<bool> dupPnmrDone{false};
                std::thread dupPnmrThread([&]() {
                    httplib::Client cli("127.0.0.1", r12Port);
                    cli.set_connection_timeout(5, 0);
                    cli.set_read_timeout(5, 0);
                    auto st = cli.Get("/state");
                    if (st && st->status == 200)
                        dupPnmrCount = static_cast<int>(parseJson(st->body).getProperty("region_count", -1));
                    dupPnmrDone.store(true);
                });
                waitOnMessageThread([&]() { return dupPnmrDone.load(); }, 5000);
                dupPnmrThread.join();
                CHECK(dupPnmrCount == 1);
            }
            r12Proc.reset();
        }
        capDir.deleteRecursively();
    }

    std::cout << "ProcessorIpcTests passed!\n";
    return 0;
}
