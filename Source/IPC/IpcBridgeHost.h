#pragma once

#include "IpcTypes.h"
#include "../JuceHeader.h"
#include "../Models/Project.h"
#include "../Undo/PitchUndoManager.h"

#include <vector>

namespace pitchnet::ipc
{

struct CaptureRegionResult
{
    bool ok = false;
    juce::String mode;
    juce::String error;
};

/**
 * Decoupled host interface consumed by HttpControlBridge.
 * All methods are invoked strictly on JUCE's message thread.
 */
class IpcBridgeHost
{
public:
    virtual ~IpcBridgeHost() = default;

    virtual juce::String getInstanceUuid() const { return {}; }
    virtual juce::String getTrackName() const = 0;
    virtual juce::String getPluginFormat() const = 0;
    virtual double getSampleRate() const = 0;
    virtual double getBpm() const = 0;
    virtual double getPlayheadSec() const = 0;
    virtual int getRegionCount() const = 0;
    virtual std::vector<CaptureRegionInfo> getCaptureRegions() const { return {}; }
    virtual double getTimelineOffsetSeconds() const { return 0.0; }
    virtual bool isInteractiveDragActive() const { return false; }
    virtual bool isActiveProjectHydratedForEditing() const { return true; }
    virtual juce::String getActiveRegionKey() const { return {}; }
    virtual bool shouldPublishDescriptor() const { return true; }
    virtual juce::String getInstanceRole() const { return "primary"; }
    virtual bool isAraBound() const { return false; }
    virtual juce::StringArray getAraRoles() const { return {}; }
    virtual bool hasEditorOpen() const { return false; }

    virtual Project* getActiveProject() = 0;
    virtual Project* getProjectForRegionKey(const juce::String& regionKey)
    {
        juce::ignoreUnused(regionKey);
        return getActiveProject();
    }
    virtual PitchUndoManager* getActiveUndoManager() = 0;

    virtual void onProjectEdited(Project& project, bool noteListChanged, bool needsResynthesis) = 0;
    virtual CaptureRegionResult triggerCaptureRegion(juce::int64 startSample,
                                                     juce::int64 endSample) = 0;
};

} // namespace pitchnet::ipc
