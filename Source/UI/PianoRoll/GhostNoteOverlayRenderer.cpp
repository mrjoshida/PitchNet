#include "GhostNoteOverlayRenderer.h"

#include "../Components/AppFont.h"

#include <algorithm>
#include <cmath>

namespace
{
void hashBytes(std::uint64_t& hash, const void* data, size_t len) noexcept
{
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < len; ++i)
    {
        hash ^= static_cast<std::uint64_t>(bytes[i]);
        hash *= 1099511628211ull;
    }
}

void hashString(std::uint64_t& hash, const juce::String& str) noexcept
{
    const auto utf8 = str.toUTF8();
    const char* ptr = utf8.getAddress();
    const size_t len = ptr != nullptr ? std::strlen(ptr) : 0;
    hashBytes(hash, ptr, len);
    const unsigned char sep = 0xFF;
    hashBytes(hash, &sep, 1);
}
} // namespace

std::uint64_t GhostNoteOverlayRenderer::computeSignature(
    const std::vector<std::shared_ptr<const pitchnet::ghost::SharedTrackSnapshot>>& list)
{
    std::uint64_t hash = 14695981039346656037ull;
    for (const auto& snap : list)
    {
        if (!snap)
            continue;
        hashString(hash, snap->instanceId);
        const auto rev = snap->revision;
        const auto argb = snap->colour.getARGB();
        hashBytes(hash, &rev, sizeof(rev));
        hashBytes(hash, &argb, sizeof(argb));
    }
    return hash;
}

void GhostNoteOverlayRenderer::setSnapshots(
    std::vector<std::shared_ptr<const pitchnet::ghost::SharedTrackSnapshot>> nextSnapshots)
{
    const auto nextSig = computeSignature(nextSnapshots);
    snapshots = std::move(nextSnapshots);
    if (nextSig != snapshotSignature)
    {
        snapshotSignature = nextSig;
        invalidateCache();
    }
}

void GhostNoteOverlayRenderer::invalidateCache() noexcept
{
    ghostLayer = {};
}

void GhostNoteOverlayRenderer::drawGhostNotes(
    juce::Graphics& g,
    const CoordinateMapper& mapper,
    const juce::Rectangle<int>& mainArea)
{
    if (snapshots.empty() || mainArea.isEmpty() ||
        mapper.getPixelsPerSecond() <= 0.0f ||
        mapper.getPixelsPerSemitone() <= 0.0f)
    {
        return;
    }

    const float physicalScale =
        juce::jlimit(1.0f, 3.0f, g.getInternalContext().getPhysicalPixelScaleFactor());
    const double scrollX = mapper.getScrollX();
    const double scrollY = mapper.getScrollY();

    GhostLayerKey key;
    key.scrollX = scrollX;
    key.scrollY = scrollY;
    key.displayOffset = mapper.getTimelineDisplayOffset();
    key.pixelsPerSecond = mapper.getPixelsPerSecond();
    key.pixelsPerSemitone = mapper.getPixelsPerSemitone();
    key.physicalScale = physicalScale;
    key.width = mainArea.getWidth();
    key.height = mainArea.getHeight();
    key.snapshotSignature = snapshotSignature;

    if (!ghostLayer.isValid() || !(key == cachedKey))
    {
        cachedKey = key;
        const int imgW = std::max(1, static_cast<int>(std::ceil(static_cast<float>(key.width) * physicalScale)));
        const int imgH = std::max(1, static_cast<int>(std::ceil(static_cast<float>(key.height) * physicalScale)));
        ghostLayer = juce::Image(juce::Image::ARGB, imgW, imgH, true);
        ++cacheRebuildCount;

        juce::Graphics lg(ghostLayer);
        lg.addTransform(juce::AffineTransform::scale(physicalScale));

        const double visibleHostStart = mapper.projectToTimeline(scrollX / key.pixelsPerSecond);
        const double visibleHostEnd =
            mapper.projectToTimeline((scrollX + static_cast<double>(key.width)) / key.pixelsPerSecond);
        const float noteH = key.pixelsPerSemitone;
        const float corner = std::min(4.0f, noteH * 0.35f);

        for (const auto& snap : snapshots)
        {
            if (!snap || snap->isStub || snap->notes.empty())
                continue;

            const double lowerTime = visibleHostStart - snap->maxDurationSeconds;
            auto it = std::lower_bound(
                snap->notes.begin(), snap->notes.end(), lowerTime,
                [](const pitchnet::ghost::GhostNote& n, double t) {
                    return n.startHostSeconds < t;
                });

            const auto fillCol = snap->colour.withAlpha(0.14f);
            const auto breathFillCol = snap->colour.withAlpha(0.06f);
            const auto strokeCol = snap->colour.withAlpha(0.72f);
            const auto breathStrokeCol = snap->colour.withAlpha(0.32f);
            const auto centerLineCol = snap->colour.withAlpha(0.35f);
            const float dashes[2] = {3.0f, 3.0f};

            for (; it != snap->notes.end(); ++it)
            {
                const auto& note = *it;
                if (note.startHostSeconds >= visibleHostEnd)
                    break;
                if (note.endHostSeconds() <= visibleHostStart)
                    continue;

                const float startX = mapper.timeToX(mapper.timelineToProject(note.startHostSeconds)) -
                                     static_cast<float>(scrollX);
                const float endX = mapper.timeToX(mapper.timelineToProject(note.endHostSeconds())) -
                                   static_cast<float>(scrollX);
                const float w = std::max(4.0f, endX - startX);
                const float y = mapper.midiToY(note.adjustedMidi) - static_cast<float>(scrollY);

                const juce::Rectangle<float> rect(startX, y + 0.75f, w, std::max(2.0f, noteH - 1.5f));
                if (rect.getBottom() < 0.0f || rect.getY() > static_cast<float>(key.height))
                    continue;

                lg.setColour(note.isBreathOrSibilant ? breathFillCol : fillCol);
                lg.fillRoundedRectangle(rect, corner);

                if (note.isBreathOrSibilant)
                {
                    juce::Path outline;
                    outline.addRoundedRectangle(rect.reduced(0.5f), corner);
                    juce::Path dashed;
                    juce::PathStrokeType(1.1f).createDashedStroke(dashed, outline, dashes, 2);
                    lg.setColour(breathStrokeCol);
                    lg.fillPath(dashed);
                }
                else
                {
                    lg.setColour(strokeCol);
                    lg.drawRoundedRectangle(rect.reduced(0.5f), corner, 1.5f);
                    if (w >= 14.0f)
                    {
                        const float midY = rect.getCentreY();
                        lg.setColour(centerLineCol);
                        lg.drawHorizontalLine(static_cast<int>(std::lround(midY)),
                                              rect.getX() + 3.0f, rect.getRight() - 3.0f);
                    }
                }
            }
        }
    }

    juce::Graphics::ScopedSaveState saved(g);
    g.setOpacity(1.0f);
    g.drawImage(ghostLayer,
                static_cast<float>(scrollX),
                static_cast<float>(scrollY),
                static_cast<float>(key.width),
                static_cast<float>(key.height),
                0, 0,
                ghostLayer.getWidth(),
                ghostLayer.getHeight());
}

void GhostNoteOverlayRenderer::drawIntervalBadges(
    juce::Graphics& g,
    const CoordinateMapper& mapper,
    const Project& activeProject,
    const juce::Rectangle<int>& mainArea) const
{
    if (!showIntervalBadges || snapshots.empty() || mainArea.isEmpty() ||
        mapper.getPixelsPerSecond() <= 0.0f ||
        mapper.getPixelsPerSemitone() < 9.0f)
    {
        return;
    }

    const double scrollX = mapper.getScrollX();
    const double scrollY = mapper.getScrollY();
    const float pixelsPerSecond = mapper.getPixelsPerSecond();
    const float noteH = mapper.getPixelsPerSemitone();
    const double visibleHostStart = mapper.projectToTimeline(scrollX / pixelsPerSecond);
    const double visibleHostEnd =
        mapper.projectToTimeline((scrollX + static_cast<double>(mainArea.getWidth())) / pixelsPerSecond);

    std::vector<pitchnet::ghost::GhostNote> activeNotes;
    activeNotes.reserve(activeProject.getNotes().size());
    double activeMaxDur = 0.0;
    for (const auto& note : activeProject.getNotes())
    {
        if (note.isRest())
            continue;
        if (pitchnet::ghost::isGhostNoteBreathOrSibilant(activeProject, note))
            continue;
        const double startHost = mapper.projectToTimeline(
            static_cast<double>(framesToSeconds(note.getVisualStartFrame())));
        const double dur = static_cast<double>(framesToSeconds(note.getVisualDurationFrames()));
        if (!std::isfinite(startHost) || !std::isfinite(dur) || dur <= 0.0)
            continue;
        if (startHost + dur <= visibleHostStart || startHost >= visibleHostEnd)
            continue;
        const float midi = note.getAdjustedMidiNote();
        if (!std::isfinite(midi))
            continue;
        activeMaxDur = std::max(activeMaxDur, dur);
        activeNotes.push_back({startHost, dur, midi, false});
    }

    if (activeNotes.empty())
        return;

    std::sort(activeNotes.begin(), activeNotes.end(),
              [](const pitchnet::ghost::GhostNote& a, const pitchnet::ghost::GhostNote& b) {
                  return a.startHostSeconds < b.startHostSeconds;
              });

    const auto badgeFont = AppFont::getFont(10.0f);
    std::vector<juce::Rectangle<float>> placedRects;
    const float minWorldY = static_cast<float>(scrollY) + 1.0f;
    const float maxWorldY = static_cast<float>(scrollY + mainArea.getHeight()) - 1.0f;

    for (const auto& snap : snapshots)
    {
        if (!snap || snap->isStub || snap->notes.empty())
            continue;

        const double lowerTime = visibleHostStart - snap->maxDurationSeconds;
        auto it = std::lower_bound(
            snap->notes.begin(), snap->notes.end(), lowerTime,
            [](const pitchnet::ghost::GhostNote& n, double t) {
                return n.startHostSeconds < t;
            });

        for (; it != snap->notes.end(); ++it)
        {
            const auto& ghost = *it;
            if (ghost.startHostSeconds >= visibleHostEnd)
                break;
            if (ghost.isBreathOrSibilant || ghost.endHostSeconds() <= visibleHostStart)
                continue;

            const float startX = mapper.timeToX(mapper.timelineToProject(ghost.startHostSeconds));
            const float endX = mapper.timeToX(mapper.timelineToProject(ghost.endHostSeconds()));
            const float w = endX - startX;
            if (w < 20.0f)
                continue;

            const auto interval = pitchnet::ghost::computeOverlappingIntervalSemitones(
                ghost, activeNotes, activeMaxDur);
            if (!interval.has_value())
                continue;

            const juce::String text = pitchnet::ghost::formatIntervalBadge(*interval);
            const float badgeW = static_cast<float>(
                juce::GlyphArrangement::getStringWidthInt(badgeFont, text) + 8);
            const float badgeH = 14.0f;
            const float ghostY = mapper.midiToY(ghost.adjustedMidi);

            float badgeY = ghostY - badgeH - 2.0f;
            if (badgeY < minWorldY)
                badgeY = ghostY + noteH + 2.0f;
            if (badgeY + badgeH > maxWorldY)
                continue;

            const float badgeX = startX + 2.0f;
            const juce::Rectangle<float> pill(badgeX, badgeY, badgeW, badgeH);

            bool overlaps = false;
            for (const auto& prev : placedRects)
            {
                if (prev.expanded(1.0f).intersects(pill))
                {
                    overlaps = true;
                    break;
                }
            }
            if (overlaps)
                continue;

            placedRects.push_back(pill);

            g.setColour(juce::Colour(0xCC161616u));
            g.fillRoundedRectangle(pill, 3.0f);
            g.setColour(snap->colour.withAlpha(0.85f));
            g.drawRoundedRectangle(pill.reduced(0.5f), 3.0f, 1.0f);
            g.setColour(juce::Colour(0xFFF2F2F2u));
            g.setFont(badgeFont);
            g.drawText(text, pill, juce::Justification::centred, false);
        }
    }
}
