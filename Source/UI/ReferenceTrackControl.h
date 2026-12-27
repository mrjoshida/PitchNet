#pragma once

#include "../JuceHeader.h"
#include "../Models/GhostNoteOverlay.h"
#include "Components/StyledWidgets.h"

#include <functional>
#include <memory>
#include <set>
#include <vector>

class ReferenceTrackControl : public CompactSelectionButton
{
public:
    ReferenceTrackControl();

    void setSiblings(std::vector<std::shared_ptr<const pitchnet::ghost::SharedTrackSnapshot>> nextSiblings);
    void setSelectedIds(std::set<juce::String> nextSelected);
    void setShowIntervalBadges(bool show);
    void setCompactLabel(bool compact, bool notify = true);

    const std::set<juce::String>& getSelectedIds() const noexcept { return selectedIds; }
    bool getShowIntervalBadges() const noexcept { return showIntervalBadges; }
    bool isCompactLabel() const noexcept { return compactLabel; }
    int getPreferredWidth() const;
    juce::String getDisplayLabelForSibling(const pitchnet::ghost::SharedTrackSnapshot& snap) const;

    void showPopup();
    void paintButton(juce::Graphics& g, bool highlighted, bool down) override;

    std::function<void(const juce::String&, bool)> onTrackToggled;
    std::function<void(bool)> onShowIntervalBadgesChanged;
    std::function<void()> onClearAll;
    std::function<void()> onPreferredWidthChanged;

private:
    void refreshLabel(bool notify = true);

    std::vector<std::shared_ptr<const pitchnet::ghost::SharedTrackSnapshot>> siblings;
    std::set<juce::String> selectedIds;
    bool showIntervalBadges = false;
    bool compactLabel = false;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(ReferenceTrackControl)
};
