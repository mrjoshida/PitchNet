#pragma once

#include "../../JuceHeader.h"
#include "../../Models/GhostNoteOverlay.h"
#include "CoordinateMapper.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

class GhostNoteOverlayRenderer
{
public:
    GhostNoteOverlayRenderer() = default;

    void setSnapshots(std::vector<std::shared_ptr<const pitchnet::ghost::SharedTrackSnapshot>> nextSnapshots);
    const std::vector<std::shared_ptr<const pitchnet::ghost::SharedTrackSnapshot>>&
    getSnapshots() const noexcept
    {
        return snapshots;
    }

    void setShowIntervalBadges(bool show) noexcept { showIntervalBadges = show; }
    bool getShowIntervalBadges() const noexcept { return showIntervalBadges; }

    void invalidateCache() noexcept;
    std::uint64_t getCacheRebuildCount() const noexcept { return cacheRebuildCount; }

    void drawGhostNotes(juce::Graphics& g,
                        const CoordinateMapper& mapper,
                        const juce::Rectangle<int>& mainArea);

    void drawIntervalBadges(juce::Graphics& g,
                            const CoordinateMapper& mapper,
                            const Project& activeProject,
                            const juce::Rectangle<int>& mainArea,
                            std::optional<std::pair<double, double>> activeClipSpanProject = std::nullopt) const;

private:
    struct GhostLayerKey
    {
        double scrollX = 0.0;
        double scrollY = 0.0;
        double displayOffset = 0.0;
        float pixelsPerSecond = 0.0f;
        float pixelsPerSemitone = 0.0f;
        float physicalScale = 1.0f;
        int width = 0;
        int height = 0;
        std::uint64_t snapshotSignature = 0;

        bool operator==(const GhostLayerKey& other) const noexcept
        {
            return scrollX == other.scrollX &&
                   scrollY == other.scrollY &&
                   displayOffset == other.displayOffset &&
                   pixelsPerSecond == other.pixelsPerSecond &&
                   pixelsPerSemitone == other.pixelsPerSemitone &&
                   physicalScale == other.physicalScale &&
                   width == other.width &&
                   height == other.height &&
                   snapshotSignature == other.snapshotSignature;
        }
    };

    static std::uint64_t computeSignature(
        const std::vector<std::shared_ptr<const pitchnet::ghost::SharedTrackSnapshot>>& list);

    std::vector<std::shared_ptr<const pitchnet::ghost::SharedTrackSnapshot>> snapshots;
    std::uint64_t snapshotSignature = 0;
    bool showIntervalBadges = false;

    GhostLayerKey cachedKey;
    juce::Image ghostLayer;
    std::uint64_t cacheRebuildCount = 0;
};
