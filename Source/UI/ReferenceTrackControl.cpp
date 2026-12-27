#include "ReferenceTrackControl.h"
#include "Components/PitchPopupMenu.h"

#include <map>

namespace
{
class ReferenceMenuItemComponent final : public juce::PopupMenu::CustomComponent
{
public:
    ReferenceMenuItemComponent(juce::String text,
                               juce::Colour swatchColour,
                               bool selected,
                               bool hasSwatch)
        : juce::PopupMenu::CustomComponent(true),
          itemText(std::move(text)),
          swatch(swatchColour),
          isSelected(selected),
          drawSwatch(hasSwatch)
    {
        setOpaque(false);
    }

    void getIdealSize(int& idealWidth, int& idealHeight) override
    {
        const int textWidth = juce::GlyphArrangement::getStringWidthInt(
            AppFont::getFont(13.5f), itemText);
        idealWidth = textWidth + (drawSwatch ? 56 : 44);
        idealHeight = 26;
    }

    void paint(juce::Graphics& g) override
    {
        const auto area = getLocalBounds().toFloat();
        if (isItemHighlighted())
        {
            g.setColour(juce::Colour(0xFF171717u));
            g.fillRoundedRectangle(area.reduced(2.0f, 1.0f), 5.0f);
        }

        float x = 9.0f;
        if (isSelected)
        {
            g.setColour(juce::Colour(0xFFEFEFEFu));
            juce::Path tick;
            const float cy = area.getCentreY();
            tick.startNewSubPath(x, cy + 0.5f);
            tick.lineTo(x + 3.0f, cy + 3.5f);
            tick.lineTo(x + 8.0f, cy - 3.0f);
            g.strokePath(tick, juce::PathStrokeType(1.6f));
        }
        x += 14.0f;

        if (drawSwatch)
        {
            g.setColour(swatch);
            g.fillEllipse(x, area.getCentreY() - 4.0f, 8.0f, 8.0f);
            x += 14.0f;
        }

        const auto* menuItem = getItem();
        const bool enabled = menuItem == nullptr || menuItem->isEnabled;
        g.setColour(APP_COLOR_TEXT_PRIMARY.withMultipliedAlpha(enabled ? 1.0f : 0.45f));
        g.setFont(AppFont::getFont(13.5f));
        g.drawFittedText(itemText,
                         juce::Rectangle<int>(static_cast<int>(x), 0,
                                              juce::jmax(10, getWidth() - static_cast<int>(x) - 10),
                                              getHeight()),
                         juce::Justification::centredLeft, 1);
    }

private:
    juce::String itemText;
    juce::Colour swatch;
    bool isSelected = false;
    bool drawSwatch = false;
};

constexpr int kTrackBaseId = 9000;
constexpr int kToggleBadgesId = 8990;
constexpr int kClearAllId = 8991;
} // namespace

ReferenceTrackControl::ReferenceTrackControl()
{
    refreshLabel();
    onClick = [this] { showPopup(); };
}

void ReferenceTrackControl::setSiblings(
    std::vector<std::shared_ptr<const pitchnet::ghost::SharedTrackSnapshot>> nextSiblings)
{
    siblings = std::move(nextSiblings);
    refreshLabel();
}

void ReferenceTrackControl::setSelectedIds(std::set<juce::String> nextSelected)
{
    selectedIds = std::move(nextSelected);
    refreshLabel();
}

void ReferenceTrackControl::setShowIntervalBadges(bool show)
{
    showIntervalBadges = show;
    repaint();
}

void ReferenceTrackControl::setCompactLabel(bool compact, bool notify)
{
    if (compactLabel == compact)
        return;
    compactLabel = compact;
    refreshLabel(notify);
}

juce::String ReferenceTrackControl::getDisplayLabelForSibling(
    const pitchnet::ghost::SharedTrackSnapshot& snap) const
{
    int matches = 0;
    for (const auto& item : siblings)
        if (item && item->trackName.equalsIgnoreCase(snap.trackName))
            ++matches;

    if (matches > 1 && snap.instanceId.isNotEmpty())
        return snap.trackName + " (" + snap.instanceId.substring(0, 4) + ")";
    return snap.trackName;
}

void ReferenceTrackControl::refreshLabel(bool notify)
{
    int activeSelectedCount = 0;
    juce::StringArray selectedNames;
    for (const auto& item : siblings)
    {
        if (item && selectedIds.count(item->instanceId) > 0)
        {
            ++activeSelectedCount;
            selectedNames.add(getDisplayLabelForSibling(*item));
        }
    }

    const juce::String base = compactLabel ? "Ref" : "Reference";
    const juce::String nextText = activeSelectedCount > 0
                                      ? (base + " (" + juce::String(activeSelectedCount) + ")")
                                      : base;

    if (selectedNames.isEmpty())
        setTooltip("Reference Tracks: overlay sibling PitchNet instances");
    else
        setTooltip("Reference Tracks: " + selectedNames.joinIntoString(", "));

    if (getButtonText() == nextText)
    {
        repaint();
        return;
    }

    setButtonText(nextText);
    if (notify && onPreferredWidthChanged)
        onPreferredWidthChanged();
    repaint();
}

int ReferenceTrackControl::getPreferredWidth() const
{
    const int minWidth = compactLabel ? 48 : 82;
    const int pad = selectedIds.empty() ? 18 : 28;
    const int textWidth = juce::GlyphArrangement::getStringWidthInt(
        AppFont::getFont(13.0f), getButtonText());
    return juce::jmax(minWidth, textWidth + pad);
}

void ReferenceTrackControl::paintButton(juce::Graphics& g, bool highlighted, bool down)
{
    auto colour = juce::Colour(0xFF30302Eu);
    if (down)
        colour = colour.brighter(0.10f);
    else if (highlighted)
        colour = colour.brighter(0.05f);

    g.setColour(colour);
    g.fillRoundedRectangle(getLocalBounds().toFloat(), 5.0f);

    std::optional<juce::Colour> indicatorColour;
    for (const auto& item : siblings)
    {
        if (item && selectedIds.count(item->instanceId) > 0)
        {
            indicatorColour = item->colour;
            break;
        }
    }

    auto textArea = getLocalBounds().reduced(4, 0);
    if (indicatorColour.has_value())
    {
        g.setColour(*indicatorColour);
        g.fillEllipse(7.0f, static_cast<float>(getHeight()) * 0.5f - 3.0f, 6.0f, 6.0f);
        textArea.removeFromLeft(11);
    }

    g.setColour(juce::Colour(0xFFE6E6E6u).withMultipliedAlpha(isEnabled() ? 1.0f : 0.5f));
    g.setFont(AppFont::getFont(13.0f));
    g.drawFittedText(getButtonText(), textArea, juce::Justification::centred, 1);
}

void ReferenceTrackControl::showPopup()
{
    juce::PopupMenu menu;
    auto* laf = &pitchPopupMenu::getLookAndFeel();
    menu.setLookAndFeel(laf);

    std::vector<juce::String> idLookup;
    if (siblings.empty())
    {
        menu.addItem(8989, "No other PitchNet tracks active", false, false);
    }
    else
    {
        idLookup.reserve(siblings.size());
        std::map<juce::String, int> nameCounts;
        for (const auto& item : siblings)
            if (item)
                ++nameCounts[item->trackName.toLowerCase()];

        for (size_t i = 0; i < siblings.size(); ++i)
        {
            const auto& item = siblings[i];
            if (!item)
                continue;
            juce::String label = item->trackName;
            if (nameCounts[item->trackName.toLowerCase()] > 1 && item->instanceId.isNotEmpty())
                label += " (" + item->instanceId.substring(0, 4) + ")";

            const bool isSelected = selectedIds.count(item->instanceId) > 0;
            idLookup.push_back(item->instanceId);
            menu.addCustomItem(
                kTrackBaseId + static_cast<int>(idLookup.size()) - 1,
                std::make_unique<ReferenceMenuItemComponent>(
                    label, item->colour, isSelected, true),
                nullptr, label);
        }
    }

    menu.addSeparator();
    menu.addCustomItem(
        kToggleBadgesId,
        std::make_unique<ReferenceMenuItemComponent>(
            "Show Interval Badges", juce::Colour(), showIntervalBadges, false),
        nullptr, "Show Interval Badges");

    const bool anySelected = !selectedIds.empty();
    if (anySelected)
    {
        menu.addItem(kClearAllId, "Clear All", true, false);
    }

    menu.showMenuAsync(
        juce::PopupMenu::Options()
            .withTargetComponent(this)
            .withMinimumWidth(juce::jmax(190, getWidth())),
        [safeThis = juce::Component::SafePointer<ReferenceTrackControl>(this),
         ids = std::move(idLookup)](int result) {
            if (safeThis == nullptr || result == 0)
                return;

            if (result == kToggleBadgesId)
            {
                const bool next = !safeThis->showIntervalBadges;
                safeThis->showIntervalBadges = next;
                safeThis->repaint();
                if (safeThis->onShowIntervalBadgesChanged)
                    safeThis->onShowIntervalBadgesChanged(next);
                return;
            }

            if (result == kClearAllId)
            {
                safeThis->selectedIds.clear();
                safeThis->refreshLabel();
                if (safeThis->onClearAll)
                    safeThis->onClearAll();
                return;
            }

            const int idx = result - kTrackBaseId;
            if (idx >= 0 && idx < static_cast<int>(ids.size()))
            {
                const juce::String& id = ids[static_cast<size_t>(idx)];
                const bool nowSelected = safeThis->selectedIds.count(id) == 0;
                if (nowSelected)
                    safeThis->selectedIds.insert(id);
                else
                    safeThis->selectedIds.erase(id);
                safeThis->refreshLabel();
                if (safeThis->onTrackToggled)
                    safeThis->onTrackToggled(id, nowSelected);
            }
        });
}
