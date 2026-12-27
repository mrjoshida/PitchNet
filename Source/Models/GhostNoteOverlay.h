#pragma once

#include "../Audio/BreathSibilanceDetector.h"
#include "../JuceHeader.h"
#include "../Utils/Constants.h"
#include "PolyphonicTake.h"
#include "Project.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace pitchnet::ghost
{

struct GhostNote
{
    double startHostSeconds = 0.0;
    double durationSeconds = 0.0;
    float adjustedMidi = 60.0f;
    bool isBreathOrSibilant = false;

    double endHostSeconds() const noexcept { return startHostSeconds + durationSeconds; }
};

struct SharedTrackSnapshot
{
    juce::String instanceId;
    juce::String trackName;
    juce::Colour colour;
    bool hasHostColour = false;
    int keyRoot = 0;
    ScaleMode keyMode = ScaleMode::Chromatic;
    bool isStub = false;
    std::uint64_t revision = 0;
    double maxDurationSeconds = 0.0;
    std::vector<GhostNote> notes;
};

inline juce::Colour pickGhostTrackColour(const juce::String& seed)
{
    constexpr std::array<juce::uint32, 8> kPalette {{
        0xFF4FD1E8u,
        0xFF5CE0A8u,
        0xFF7AA6FFu,
        0xFFB98EFFu,
        0xFFF27CA8u,
        0xFFF59B6Eu,
        0xFFE8C95Au,
        0xFF45C4B0u
    }};

    std::uint64_t hash = 14695981039346656037ull;
    const auto utf8 = seed.toUTF8();
    const char* ptr = utf8.getAddress();
    while (ptr != nullptr && *ptr != '\0')
    {
        hash ^= static_cast<std::uint64_t>(static_cast<unsigned char>(*ptr));
        hash *= 1099511628211ull;
        ++ptr;
    }
    return juce::Colour(kPalette[static_cast<size_t>(hash % kPalette.size())]);
}

inline juce::String formatIntervalBadge(int semitones)
{
    if (semitones == 0)
        return "P1";

    const juce::String prefix = semitones < 0 ? "-" : "";
    const int mag = std::abs(semitones);
    if (mag == 12)
        return prefix + "8ve";

    static constexpr std::array<const char*, 12> kSimple {{
        "P1", "m2", "M2", "m3", "M3", "P4", "TT", "P5", "m6", "M6", "m7", "M7"
    }};
    if (mag >= 1 && mag <= 11)
        return prefix + kSimple[static_cast<size_t>(mag)];

    static constexpr std::array<const char*, 12> kCompound {{
        "m9", "M9", "m10", "M10", "P11", "TT+8", "P12", "m13", "M13", "m14", "M14", "15ma"
    }};
    if (mag >= 13 && mag <= 24)
        return prefix + kCompound[static_cast<size_t>(mag - 13)];

    return (semitones > 0 ? "+" : "") + juce::String(semitones) + "st";
}

inline std::optional<int> computeOverlappingIntervalSemitones(
    const GhostNote& ghost,
    const std::vector<GhostNote>& activeNotesSorted,
    double activeMaxDurationSeconds = -1.0)
{
    if (ghost.isBreathOrSibilant ||
        !std::isfinite(ghost.startHostSeconds) ||
        !std::isfinite(ghost.durationSeconds) ||
        ghost.durationSeconds <= 0.0 ||
        !std::isfinite(ghost.adjustedMidi) ||
        activeNotesSorted.empty())
    {
        return std::nullopt;
    }

    const double ghostStart = ghost.startHostSeconds;
    const double ghostEnd = ghost.endHostSeconds();
    const double ghostMid = ghostStart + ghost.durationSeconds * 0.5;

    auto startIt = activeNotesSorted.begin();
    if (activeMaxDurationSeconds >= 0.0)
    {
        const double lowerBoundTime = ghostStart - activeMaxDurationSeconds;
        startIt = std::lower_bound(
            activeNotesSorted.begin(),
            activeNotesSorted.end(),
            lowerBoundTime,
            [](const GhostNote& item, double t) { return item.startHostSeconds < t; });
    }

    bool found = false;
    double bestOverlap = 0.0;
    double bestMidDist = std::numeric_limits<double>::max();
    float bestActiveMidi = 0.0f;

    for (auto it = startIt; it != activeNotesSorted.end(); ++it)
    {
        const auto& active = *it;
        if (active.startHostSeconds >= ghostEnd)
            break;
        if (active.isBreathOrSibilant ||
            !std::isfinite(active.startHostSeconds) ||
            !std::isfinite(active.durationSeconds) ||
            active.durationSeconds <= 0.0 ||
            !std::isfinite(active.adjustedMidi))
        {
            continue;
        }

        const double activeEnd = active.endHostSeconds();
        const double overlap = std::min(ghostEnd, activeEnd) - std::max(ghostStart, active.startHostSeconds);
        const double minRequired = std::min(0.02, 0.15 * std::min(ghost.durationSeconds, active.durationSeconds));
        if (overlap <= 0.0 || overlap < minRequired)
            continue;

        const double activeMid = active.startHostSeconds + active.durationSeconds * 0.5;
        const double midDist = std::abs(ghostMid - activeMid);
        constexpr double kEps = 1.0e-6;
        if (!found || overlap > bestOverlap + kEps ||
            (std::abs(overlap - bestOverlap) <= kEps && midDist < bestMidDist))
        {
            found = true;
            bestOverlap = overlap;
            bestMidDist = midDist;
            bestActiveMidi = active.adjustedMidi;
        }
    }

    if (!found)
        return std::nullopt;

    const double diff = static_cast<double>(ghost.adjustedMidi) - static_cast<double>(bestActiveMidi);
    if (!std::isfinite(diff) || std::abs(diff) > 256.0)
        return std::nullopt;
    return static_cast<int>(std::lround(diff));
}

inline bool isGhostNoteBreathOrSibilant(const Project& project, const Note& note)
{
    const auto& labels = project.getAudioData().breathSibilance;
    if (labels.empty())
        return false;

    const int start = std::max(0, note.getSrcStartFrame());
    const int end = std::min(note.getSrcEndFrame(), static_cast<int>(labels.size()));
    if (end <= start)
        return false;

    int noiseCount = 0;
    for (int f = start; f < end; ++f)
    {
        if (breathsibilance::isNoise(labels[static_cast<size_t>(f)]))
            ++noiseCount;
    }
    return noiseCount * 2 >= (end - start);
}

inline void normalizeSnapshotNotes(SharedTrackSnapshot& snapshot)
{
    auto& notes = snapshot.notes;
    notes.erase(
        std::remove_if(notes.begin(), notes.end(), [](const GhostNote& n) {
            return !std::isfinite(n.startHostSeconds) ||
                   !std::isfinite(n.durationSeconds) ||
                   n.durationSeconds <= 0.0 ||
                   !std::isfinite(n.adjustedMidi);
        }),
        notes.end());

    std::sort(notes.begin(), notes.end(), [](const GhostNote& a, const GhostNote& b) {
        if (a.startHostSeconds != b.startHostSeconds)
            return a.startHostSeconds < b.startHostSeconds;
        if (a.durationSeconds != b.durationSeconds)
            return a.durationSeconds < b.durationSeconds;
        return a.adjustedMidi < b.adjustedMidi;
    });

    double maxDur = 0.0;
    for (const auto& n : notes)
        maxDur = std::max(maxDur, n.durationSeconds);
    snapshot.maxDurationSeconds = maxDur;
}

inline SharedTrackSnapshot buildTrackSnapshotFromProject(
    const Project& project,
    const juce::String& instanceId,
    const juce::String& trackName,
    double timelineOffsetSeconds,
    std::optional<juce::Colour> hostColour = std::nullopt,
    bool isStub = false,
    std::optional<std::pair<double, double>> clipHostSpan = std::nullopt)
{
    SharedTrackSnapshot snap;
    snap.instanceId = instanceId;
    snap.trackName = trackName.isNotEmpty() ? trackName : "PitchNet";
    snap.hasHostColour = hostColour.has_value();
    snap.colour = hostColour.has_value()
                      ? *hostColour
                      : pickGhostTrackColour(instanceId.isNotEmpty() ? instanceId : snap.trackName);
    snap.isStub = isStub;

    snap.keyRoot = project.getScaleRootNote();
    const auto preferred = project.getPreferredScaleMode();
    if (preferred != ScaleMode::None && preferred != ScaleMode::Chromatic)
        snap.keyMode = preferred;
    else if (project.getDetectedScaleMode() != ScaleMode::None)
        snap.keyMode = project.getDetectedScaleMode();
    else
        snap.keyMode = project.getScaleMode();

    const double safeOffset = std::isfinite(timelineOffsetSeconds) ? timelineOffsetSeconds : 0.0;
    const auto clampToClip = [&](double& start, double& end) -> bool {
        if (!clipHostSpan.has_value())
            return end > start;
        start = std::max(start, clipHostSpan->first);
        end = std::min(end, clipHostSpan->second);
        return end > start;
    };

    if (const auto take = project.getPolyphonicTake(); take != nullptr && take->hasAnalysis())
    {
        const auto& analysis = *take->analysis;
        const auto& edits = project.getPolyphonicEdits();
        polyphonic::forEachNoteAsEdited(
            analysis, edits, [&](int, int idx, const polyphonic::NoteEdit& edit) {
                if (edit.mute || idx < 0 || static_cast<size_t>(idx) >= analysis.notes.size())
                    return;
                const auto& note = analysis.notes[static_cast<size_t>(idx)];
                const auto map = polyphonic::stretchMap(analysis, idx, edit);
                const double lastOut =
                    map.cuts() ? map.end + 1.0 : map.outputFrame(note.endFrame + 1.0);
                double start =
                    analysis.frameToSeconds(note.startFrame) + edit.timeOffsetSeconds + safeOffset;
                double end =
                    analysis.frameToSeconds(lastOut) + edit.timeOffsetSeconds + safeOffset;
                if (!std::isfinite(start) || !std::isfinite(end) || !clampToClip(start, end))
                    return;
                const double dur = end - start;
                const float midi = note.medianMidi() + edit.semitones;
                if (std::isfinite(dur) && dur > 0.0 && std::isfinite(midi))
                    snap.notes.push_back({start, dur, midi, false});
            });
    }

    else
    {
        for (const auto& note : project.getNotes())
        {
            if (note.isRest())
                continue;
            double start = static_cast<double>(framesToSeconds(note.getVisualStartFrame())) + safeOffset;
            double end = static_cast<double>(framesToSeconds(note.getVisualEndFrame())) + safeOffset;
            if (!std::isfinite(start) || !std::isfinite(end) || !clampToClip(start, end))
                continue;
            const double dur = end - start;
            const float midi = note.getAdjustedMidiNote();
            if (!std::isfinite(dur) || dur <= 0.0 || !std::isfinite(midi))
                continue;
            snap.notes.push_back({start, dur, midi, isGhostNoteBreathOrSibilant(project, note)});
        }
    }

    normalizeSnapshotNotes(snap);
    return snap;
}

} // namespace pitchnet::ghost
