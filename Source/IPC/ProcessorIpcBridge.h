#pragma once

#include "HttpControlBridge.h"
#include "IpcBridgeHost.h"

#include <memory>

class PitchNetAudioProcessor;

namespace pitchnet::ipc
{

/**
 * Connects a PitchNetAudioProcessor instance to its localhost HttpControlBridge.
 * Kept isolated inside Source/IPC/ so PluginProcessor.h/.cpp diffs stay minimal.
 */
class ProcessorIpcBridge final : public IpcBridgeHost
{
public:
    explicit ProcessorIpcBridge(PitchNetAudioProcessor& processor);
    ~ProcessorIpcBridge() override;

    bool start();
    void stop();
    void refreshDescriptorAsync();

    int getPort() const noexcept;
    const juce::String& getUuid() const noexcept;
    const juce::File& getDescriptorFile() const noexcept;

    // IpcBridgeHost
    juce::String getInstanceUuid() const override;
    juce::String getTrackName() const override;
    juce::String getPluginFormat() const override;
    double getSampleRate() const override;
    double getBpm() const override;
    double getPlayheadSec() const override;
    int getRegionCount() const override;
    std::vector<CaptureRegionInfo> getCaptureRegions() const override;
    double getTimelineOffsetSeconds() const override;
    bool isInteractiveDragActive() const override;
    bool isActiveProjectHydratedForEditing() const override;
    juce::String getActiveRegionKey() const override;
    bool shouldPublishDescriptor() const override;
    juce::String getInstanceRole() const override;
    bool isAraBound() const override;
    juce::StringArray getAraRoles() const override;
    bool hasEditorOpen() const override;

    Project* getActiveProject() override;
    Project* getProjectForRegionKey(const juce::String& regionKey) override;
    PitchUndoManager* getActiveUndoManager() override;

    void onProjectEdited(Project& project, bool noteListChanged, bool needsResynthesis) override;
    CaptureRegionResult triggerCaptureRegion(juce::int64 startSample,
                                             juce::int64 endSample) override;

private:
    bool hasAnyHydratedProject() const;

    PitchNetAudioProcessor& processor;
    std::unique_ptr<HttpControlBridge> bridge;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(ProcessorIpcBridge)
};

} // namespace pitchnet::ipc
