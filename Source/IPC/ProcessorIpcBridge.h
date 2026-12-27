#pragma once

#include "HttpControlBridge.h"
#include "IpcBridgeHost.h"

#include <atomic>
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

    // IpcBridgeHost (message thread only)
    juce::String getTrackName() const override;
    juce::String getPluginFormat() const override;
    double getSampleRate() const override;
    double getBpm() const override;
    double getPlayheadSec() const override;
    int getRegionCount() const override;

    Project* getActiveProject() override;
    PitchUndoManager* getActiveUndoManager() override;

    void onProjectEdited(Project& project, bool needsResynthesis) override;
    CaptureRegionResult triggerCaptureRegion(juce::int64 startSample,
                                             juce::int64 endSample) override;

private:
    PitchNetAudioProcessor& processor;
    std::shared_ptr<std::atomic<bool>> alive = std::make_shared<std::atomic<bool>>(true);
    std::unique_ptr<HttpControlBridge> bridge;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(ProcessorIpcBridge)
};

} // namespace pitchnet::ipc
