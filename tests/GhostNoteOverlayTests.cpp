#include "../Source/Audio/BreathSibilanceDetector.h"
#include "../Source/Models/GhostNoteOverlay.h"
#include "../Source/Models/PolyphonicTake.h"
#include "../Source/Models/Project.h"
#include "../Source/Models/SharedNoteSummaryBus.h"
#include "../Source/UI/PianoRoll/CoordinateMapper.h"
#include "../Source/UI/PianoRoll/GhostNoteOverlayRenderer.h"
#include "../Source/UI/ReferenceTrackControl.h"
#include "../Source/Utils/Constants.h"
#include "TestAssert.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <thread>
#include <vector>

namespace
{

Project makeVocalProject(const std::vector<float>& midiNotes, bool markLastBreath = false)
{
    Project project;
    project.setProjectKey(7, ScaleMode::Major);
    constexpr int kFramesPerNote = 40;
    const int n = static_cast<int>(midiNotes.size());
    for (int i = 0; i < n; ++i)
    {
        Note note(i * kFramesPerNote, (i + 1) * kFramesPerNote, midiNotes[static_cast<size_t>(i)]);
        project.addNote(note);
    }

    auto& audio = project.getAudioData();
    audio.sampleRate = SAMPLE_RATE;
    const int totalFrames = n * kFramesPerNote;
    audio.melSpectrogram.assign(static_cast<size_t>(totalFrames), std::vector<float>(1, 0.0f));
    audio.breathSibilance.assign(static_cast<size_t>(totalFrames), breathsibilance::None);
    if (markLastBreath && n > 0)
    {
        for (int f = (n - 1) * kFramesPerNote; f < totalFrames; ++f)
            audio.breathSibilance[static_cast<size_t>(f)] = breathsibilance::Breath;
    }
    return project;
}

bool imageHasAnyOpaquePixel(const juce::Image& img)
{
    for (int y = 0; y < img.getHeight(); ++y)
        for (int x = 0; x < img.getWidth(); ++x)
            if (img.getPixelAt(x, y).getAlpha() > 0)
                return true;
    return false;
}

bool imageDiffers(const juce::Image& a, const juce::Image& b)
{
    if (a.getWidth() != b.getWidth() || a.getHeight() != b.getHeight())
        return true;
    for (int y = 0; y < a.getHeight(); ++y)
        for (int x = 0; x < a.getWidth(); ++x)
            if (a.getPixelAt(x, y) != b.getPixelAt(x, y))
                return true;
    return false;
}

} // namespace

int main()
{
    // 1. Interval badge parity with pitchnet-reaper/theory.py
    {
        CHECK(pitchnet::ghost::formatIntervalBadge(0) == "P1");
        CHECK(pitchnet::ghost::formatIntervalBadge(1) == "m2");
        CHECK(pitchnet::ghost::formatIntervalBadge(2) == "M2");
        CHECK(pitchnet::ghost::formatIntervalBadge(3) == "m3");
        CHECK(pitchnet::ghost::formatIntervalBadge(4) == "M3");
        CHECK(pitchnet::ghost::formatIntervalBadge(5) == "P4");
        CHECK(pitchnet::ghost::formatIntervalBadge(6) == "TT");
        CHECK(pitchnet::ghost::formatIntervalBadge(7) == "P5");
        CHECK(pitchnet::ghost::formatIntervalBadge(8) == "m6");
        CHECK(pitchnet::ghost::formatIntervalBadge(9) == "M6");
        CHECK(pitchnet::ghost::formatIntervalBadge(10) == "m7");
        CHECK(pitchnet::ghost::formatIntervalBadge(11) == "M7");
        CHECK(pitchnet::ghost::formatIntervalBadge(12) == "8ve");
        CHECK(pitchnet::ghost::formatIntervalBadge(-3) == "-m3");
        CHECK(pitchnet::ghost::formatIntervalBadge(-7) == "-P5");
        CHECK(pitchnet::ghost::formatIntervalBadge(-12) == "-8ve");
        CHECK(pitchnet::ghost::formatIntervalBadge(14) == "M9");
        CHECK(pitchnet::ghost::formatIntervalBadge(24) == "15ma");
        CHECK(pitchnet::ghost::formatIntervalBadge(26) == "+26st");
        CHECK(pitchnet::ghost::formatIntervalBadge(-26) == "-26st");
    }

    // 2. Deterministic track colour hashing
    {
        const auto c1 = pitchnet::ghost::pickGhostTrackColour("uuid-abc-123");
        const auto c2 = pitchnet::ghost::pickGhostTrackColour("uuid-abc-123");
        CHECK(c1 == c2);
        CHECK(c1.getAlpha() == 255);
    }

    // 3. SharedNoteSummaryBus publish, sorting, self/stub exclusion, metadata update, removal
    {
        pitchnet::ghost::SharedNoteSummaryBus bus;
        int notifyCount = 0;
        auto listener = bus.addListener([&]() { ++notifyCount; });

        pitchnet::ghost::SharedTrackSnapshot bSnap;
        bSnap.instanceId = "inst-b";
        bSnap.trackName = "Zulu Backing";
        bSnap.notes.push_back({2.0, 0.5, 67.0f, false});
        bSnap.notes.push_back({1.0, 0.5, 64.0f, false});
        const auto rev1 = bus.publishSnapshot(bSnap);
        CHECK(rev1 == 1);
        CHECK(notifyCount == 1);

        pitchnet::ghost::SharedTrackSnapshot aSnap;
        aSnap.instanceId = "inst-a";
        aSnap.trackName = "Alpha Lead";
        aSnap.notes.push_back({0.5, 0.5, 60.0f, false});
        const auto rev2 = bus.publishSnapshot(aSnap);
        CHECK(rev2 == 2);

        // Stub snapshot removes existing entry and never appears in sibling list
        pitchnet::ghost::SharedTrackSnapshot stubSnap;
        stubSnap.instanceId = "inst-stub";
        stubSnap.trackName = "Stub";
        stubSnap.isStub = true;
        CHECK(bus.publishSnapshot(stubSnap) == 0);

        const auto allSiblings = bus.getSiblingSnapshots("");
        CHECK(allSiblings.size() == 2);
        CHECK(allSiblings[0]->instanceId == "inst-a");
        CHECK(allSiblings[1]->instanceId == "inst-b");
        CHECK(allSiblings[1]->notes[0].startHostSeconds == 1.0); // sorted ascending

        const auto excludeA = bus.getSiblingSnapshots("inst-a");
        CHECK(excludeA.size() == 1 && excludeA[0]->instanceId == "inst-b");

        bus.updateTrackMetadata("inst-b", "Beta Harm", juce::Colour(0xFF4FD1E8u));
        const auto afterMeta = bus.getSiblingSnapshots("");
        CHECK(afterMeta[1]->trackName == "Beta Harm");
        CHECK(afterMeta[1]->hasHostColour);
        CHECK(afterMeta[1]->revision > rev2);

        // Colour-only update with empty name preserves existing trackName
        bus.updateTrackMetadata("inst-b", "", juce::Colour(0xFFF59B6Eu));
        const auto afterColourOnly = bus.getSiblingSnapshots("");
        CHECK(afterColourOnly[1]->trackName == "Beta Harm");
        CHECK(afterColourOnly[1]->colour == juce::Colour(0xFFF59B6Eu));

        bus.removeInstance("inst-a");
        CHECK(bus.getSiblingSnapshots("").size() == 1);
        listener.reset();
        const int frozenCount = notifyCount;
        bus.removeInstance("inst-b");
        CHECK(notifyCount == frozenCount);
        CHECK(bus.getSiblingSnapshots("").empty());
    }

    // 4. Overlap interval math: greatest overlap, tie-break, breath exclusion, tiny touch filter
    {
        std::vector<pitchnet::ghost::GhostNote> active = {
            {0.0, 0.5, 60.0f, false}, // C4
            {0.5, 0.5, 64.0f, false}, // E4
            {1.0, 0.5, 67.0f, true}   // Breath (ignored)
        };

        // Mostly overlaps E4 (0.4s vs 0.1s on C4) -> G4 vs E4 = m3 (+3)
        const auto g1 = pitchnet::ghost::GhostNote{0.4, 0.5, 67.0f, false};
        const auto i1 = pitchnet::ghost::computeOverlappingIntervalSemitones(g1, active, 0.5);
        CHECK(i1.has_value() && *i1 == 3);

        // Equal overlap (0.2s on C4 and 0.2s on E4); midpoint 0.5 is equidistant from C4 (0.25) and E4 (0.75)
        const auto gTie = pitchnet::ghost::GhostNote{0.3, 0.4, 67.0f, false};
        const auto iTie = pitchnet::ghost::computeOverlappingIntervalSemitones(gTie, active, 0.5);
        CHECK(iTie.has_value() && (*iTie == 3 || *iTie == 7));

        // Overlaps only breath note -> nullopt
        const auto gBreath = pitchnet::ghost::GhostNote{1.05, 0.3, 71.0f, false};
        CHECK(!pitchnet::ghost::computeOverlappingIntervalSemitones(gBreath, active, 0.5).has_value());

        // Breath ghost note -> nullopt
        const auto gSelfBreath = pitchnet::ghost::GhostNote{0.1, 0.3, 64.0f, true};
        CHECK(!pitchnet::ghost::computeOverlappingIntervalSemitones(gSelfBreath, active, 0.5).has_value());

        // Tiny boundary touch (0.005s < 0.02s threshold) -> nullopt
        const auto gTiny = pitchnet::ghost::GhostNote{0.995, 0.3, 72.0f, false};
        CHECK(!pitchnet::ghost::computeOverlappingIntervalSemitones(gTiny, active, 0.5).has_value());
    }

    // 5. buildTrackSnapshotFromProject: positive and negative ARA timeline offsets + breath flag
    {
        auto proj = makeVocalProject({67.0f, 71.0f}, true);
        const auto posSnap = pitchnet::ghost::buildTrackSnapshotFromProject(
            proj, "id-pos", "Lead", 10.0);
        CHECK(posSnap.notes.size() == 2);
        CHECK(std::abs(posSnap.notes[0].startHostSeconds - 10.0) < 0.001);
        CHECK(!posSnap.notes[0].isBreathOrSibilant);
        CHECK(posSnap.notes[1].isBreathOrSibilant);

        const auto negSnap = pitchnet::ghost::buildTrackSnapshotFromProject(
            proj, "id-neg", "Offset Neg", -0.25);
        CHECK(std::abs(negSnap.notes[0].startHostSeconds - (-0.25)) < 0.001);
    }

    // 6. GUI renderer cache & interval badge rendering + ReferenceTrackControl + async coalescing
    {
        juce::ScopedJuceInitialiser_GUI juceInit;

        // Off-thread publish coalescing & safe ScopedListener teardown
        pitchnet::ghost::SharedNoteSummaryBus asyncBus;
        std::atomic<int> asyncCalls{0};
        auto asyncListener = asyncBus.addListener([&]() { asyncCalls.fetch_add(1); });
        std::thread publisher([&]() {
            for (int i = 0; i < 30; ++i)
            {
                pitchnet::ghost::SharedTrackSnapshot s;
                s.instanceId = "worker-track";
                s.trackName = "Worker";
                s.notes.push_back({0.1 * i, 0.2, 60.0f, false});
                asyncBus.publishSnapshot(std::move(s));
            }
        });
        publisher.join();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
        while (asyncCalls.load() < 1 && std::chrono::steady_clock::now() < deadline)
            juce::MessageManager::getInstance()->runDispatchLoopUntil(10);
        CHECK(asyncCalls.load() >= 1);
        asyncListener.reset();

        // Offscreen GhostNoteOverlayRenderer painting, caching, and badge toggle
        CoordinateMapper mapper;
        mapper.setPixelsPerSecond(120.0f);
        mapper.setPixelsPerSemitone(16.0f);
        mapper.setTimelineDisplayOffset(0.0);
        mapper.setScrollX(0.0);
        mapper.setScrollY(mapper.midiToY(76.0f));

        Project activeProject = makeVocalProject({60.0f, 64.0f});
        auto ghostProj = makeVocalProject({64.0f, 67.0f});
        auto ghostSnap = std::make_shared<pitchnet::ghost::SharedTrackSnapshot>(
            pitchnet::ghost::buildTrackSnapshotFromProject(
                ghostProj, "sib-1", "Harmony High", 0.0, juce::Colour(0xFF4FD1E8u)));
        ghostSnap->revision = 1;

        GhostNoteOverlayRenderer renderer;
        renderer.setSnapshots({ghostSnap});
        const juce::Rectangle<int> area(0, 0, 420, 260);

        auto renderScene = [&](bool withBadges) -> juce::Image {
            renderer.setShowIntervalBadges(withBadges);
            juce::Image canvas(juce::Image::ARGB, area.getWidth(), area.getHeight(), true);
            juce::Graphics g(canvas);
            g.setOrigin(-static_cast<int>(mapper.getScrollX()),
                        -static_cast<int>(mapper.getScrollY()));
            renderer.drawGhostNotes(g, mapper, area);
            renderer.drawIntervalBadges(g, mapper, activeProject, area);
            return canvas;
        };

        const auto imgNoBadges = renderScene(false);
        CHECK(imageHasAnyOpaquePixel(imgNoBadges));
        CHECK(renderer.getCacheRebuildCount() == 1);

        // Cache hit on identical key + revision
        const auto imgCacheHit = renderScene(false);
        CHECK(renderer.getCacheRebuildCount() == 1);

        // Interval badges render visually when toggled on
        const auto imgWithBadges = renderScene(true);
        CHECK(imageDiffers(imgNoBadges, imgWithBadges));

        // Bumping snapshot revision invalidates cached ghost layer
        auto bumped = std::make_shared<pitchnet::ghost::SharedTrackSnapshot>(*ghostSnap);
        bumped->revision = 2;
        bumped->notes[0].adjustedMidi = 71.0f;
        renderer.setSnapshots({bumped});
        const auto imgBumped = renderScene(false);
        CHECK(renderer.getCacheRebuildCount() == 2);
        CHECK(imageDiffers(imgNoBadges, imgBumped));

        // Verify coordinate shift with negative ARA display offset
        mapper.setTimelineDisplayOffset(-0.2);
        const auto imgShifted = renderScene(false);
        CHECK(renderer.getCacheRebuildCount() == 3);
        CHECK(imageDiffers(imgBumped, imgShifted));

        // ReferenceTrackControl label + duplicate-name disambiguation
        ReferenceTrackControl control;
        auto dup1 = std::make_shared<pitchnet::ghost::SharedTrackSnapshot>(*ghostSnap);
        dup1->instanceId = "1111aaaa-0000-0000-0000-000000000001";
        dup1->trackName = "BG Vox";
        auto dup2 = std::make_shared<pitchnet::ghost::SharedTrackSnapshot>(*ghostSnap);
        dup2->instanceId = "2222bbbb-0000-0000-0000-000000000002";
        dup2->trackName = "BG Vox";
        control.setSiblings({dup1, dup2});
        CHECK(control.getDisplayLabelForSibling(*dup1) == "BG Vox (1111)");
        CHECK(control.getDisplayLabelForSibling(*dup2) == "BG Vox (2222)");
        control.setSelectedIds({dup1->instanceId});
        CHECK(control.getButtonText() == "Reference (1)");
        control.setCompactLabel(true);
        CHECK(control.getButtonText() == "Ref (1)");

        // setCompactLabel(compact, false) updates text without notifying onPreferredWidthChanged
        int widthNotifyCount = 0;
        control.onPreferredWidthChanged = [&]() { ++widthNotifyCount; };
        control.setCompactLabel(false, false);
        CHECK(control.getButtonText() == "Reference (1)");
        CHECK(widthNotifyCount == 0);
        control.setCompactLabel(true, true);
        CHECK(control.getButtonText() == "Ref (1)");
        CHECK(widthNotifyCount == 1);

        // activeClipSpanProject hides badges when active notes fall outside the span
        mapper.setTimelineDisplayOffset(0.0);
        const auto imgSpanOutside = [&]() {
            renderer.setSnapshots({ghostSnap});
            renderer.setShowIntervalBadges(true);
            juce::Image canvas(juce::Image::ARGB, area.getWidth(), area.getHeight(), true);
            juce::Graphics g(canvas);
            g.setOrigin(-static_cast<int>(mapper.getScrollX()),
                        -static_cast<int>(mapper.getScrollY()));
            renderer.drawGhostNotes(g, mapper, area);
            renderer.drawIntervalBadges(g, mapper, activeProject, area, std::make_pair(5.0, 6.0));
            return canvas;
        }();
        CHECK(!imageDiffers(imgNoBadges, imgSpanOutside));

        // Polyphonic active project computes interval badges without monophonic notes
        {
            Project polyProject;
            auto analysis = std::make_shared<polyphonic::Analysis>();
            analysis->params = polyphonic::Params::forSampleRate(44100.0);
            analysis->params.hop = 441; // 10 ms per frame for clean alignment
            polyphonic::Note polyNote;
            polyNote.id = 0;
            polyNote.startFrame = 0;
            polyNote.endFrame = 100;
            polyNote.f0.assign(101, 261.625565f); // C4
            polyNote.active = true;
            analysis->notes.push_back(polyNote);
            analysis->masks.resize(1);
            analysis->numFrames = 101;
            analysis->numSamples = 44541;
            auto take = std::make_shared<PolyphonicTake>();
            take->analysis = analysis;
            take->sourceRate = 44100.0;
            polyProject.setPolyphonicTake(take);

            auto renderPoly = [&](bool withBadges) -> juce::Image {
                renderer.setSnapshots({ghostSnap});
                renderer.setShowIntervalBadges(withBadges);
                juce::Image canvas(juce::Image::ARGB, area.getWidth(), area.getHeight(), true);
                juce::Graphics g(canvas);
                g.setOrigin(-static_cast<int>(mapper.getScrollX()),
                            -static_cast<int>(mapper.getScrollY()));
                renderer.drawGhostNotes(g, mapper, area);
                renderer.drawIntervalBadges(g, mapper, polyProject, area);
                return canvas;
            };
            const auto polyNoBadges = renderPoly(false);
            const auto polyWithBadges = renderPoly(true);
            CHECK(imageDiffers(polyNoBadges, polyWithBadges));
        }

        // Oversized viewport (8000x6000) clamps pixel budget cleanly without crashing
        {
            const juce::Rectangle<int> hugeArea(0, 0, 8000, 6000);
            juce::Image smallTarget(juce::Image::ARGB, 16, 16, true);
            juce::Graphics hg(smallTarget);
            renderer.setSnapshots({ghostSnap});
            const int prevCount = renderer.getCacheRebuildCount();
            renderer.drawGhostNotes(hg, mapper, hugeArea);
            CHECK(renderer.getCacheRebuildCount() == prevCount + 1);
        }

        // Extreme viewport (>16384 axis) clamps scale without overflow
        {
            const juce::Rectangle<int> extremeArea(0, 0, 20000, 200);
            juce::Image smallTarget(juce::Image::ARGB, 16, 16, true);
            juce::Graphics eg(smallTarget);
            renderer.setSnapshots({ghostSnap});
            const int prevCount = renderer.getCacheRebuildCount();
            renderer.drawGhostNotes(eg, mapper, extremeArea);
            CHECK(renderer.getCacheRebuildCount() == prevCount + 1);
        }
    }

    // 7. BusLifetime teardown safety, self-reset callback safety, and clipHostSpan trimming
    {
        // Bus destroyed before ScopedListener
        pitchnet::ghost::SharedNoteSummaryBus::ScopedListener danglingListener;
        {
            pitchnet::ghost::SharedNoteSummaryBus tempBus;
            danglingListener = tempBus.addListener([]() {});
            CHECK(danglingListener.isActive());
        }
        danglingListener.reset();
        CHECK(!danglingListener.isActive());

        // Callback resets its own ScopedListener synchronously without UAF
        pitchnet::ghost::SharedNoteSummaryBus syncBus;
        pitchnet::ghost::SharedNoteSummaryBus::ScopedListener selfResetListener;
        int selfResetHits = 0;
        selfResetListener = syncBus.addListener([&]() {
            ++selfResetHits;
            selfResetListener.reset();
        });
        pitchnet::ghost::SharedTrackSnapshot snap;
        snap.instanceId = "sync-1";
        snap.trackName = "Sync";
        snap.notes.push_back({0.0, 0.5, 60.0f, false});
        syncBus.publishSnapshot(snap);
        CHECK(selfResetHits == 1);
        CHECK(!selfResetListener.isActive());
        syncBus.publishSnapshot(snap);
        CHECK(selfResetHits == 1);

        // clipHostSpan trims notes crossing clip boundaries and drops notes outside
        auto trimProj = makeVocalProject({60.0f, 64.0f, 67.0f});
        const double noteDur = static_cast<double>(framesToSeconds(40));
        const double clipStart = 10.0 + noteDur * 0.5;
        const double clipEnd = 10.0 + noteDur * 1.5;
        const auto trimmed = pitchnet::ghost::buildTrackSnapshotFromProject(
            trimProj, "trim-id", "Trimmed", 10.0, std::nullopt, false,
            std::make_pair(clipStart, clipEnd));
        CHECK(trimmed.notes.size() == 2);
        CHECK(std::abs(trimmed.notes[0].startHostSeconds - clipStart) < 1e-4);
        CHECK(std::abs(trimmed.notes[0].endHostSeconds() - (10.0 + noteDur)) < 1e-4);
        CHECK(std::abs(trimmed.notes[1].startHostSeconds - (10.0 + noteDur)) < 1e-4);
        CHECK(std::abs(trimmed.notes[1].endHostSeconds() - clipEnd) < 1e-4);
        // 3rd note outside clip span is dropped

        // Polyphonic project ignores stale monophonic notes in buildTrackSnapshotFromProject
        Project mixedProj = makeVocalProject({60.0f, 62.0f});
        auto analysis = std::make_shared<polyphonic::Analysis>();
        analysis->params = polyphonic::Params::forSampleRate(44100.0);
        analysis->params.hop = 441;
        polyphonic::Note polyNote;
        polyNote.id = 0;
        polyNote.startFrame = 10;
        polyNote.endFrame = 60;
        polyNote.f0.assign(51, 329.62756f); // E4
        polyNote.active = true;
        analysis->notes.push_back(polyNote);
        analysis->masks.resize(1);
        auto take = std::make_shared<PolyphonicTake>();
        take->analysis = analysis;
        mixedProj.setPolyphonicTake(take);
        const auto polySnap = pitchnet::ghost::buildTrackSnapshotFromProject(
            mixedProj, "poly-id", "Poly", 0.0);
        CHECK(polySnap.notes.size() == 1);
        CHECK(std::abs(polySnap.notes[0].adjustedMidi - 64.0f) < 0.05f);
    }

    std::cout << "GhostNoteOverlayTests passed!\n";
    return 0;
}
