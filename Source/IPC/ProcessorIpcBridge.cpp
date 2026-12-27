#include "ProcessorIpcBridge.h"

#include "../Plugin/PluginProcessor.h"
#if JucePlugin_Enable_ARA
#include "../Plugin/ARADocumentController.h"
#endif

#include <algorithm>
#include <cmath>

namespace pitchnet::ipc
{

ProcessorIpcBridge::ProcessorIpcBridge(PitchNetAudioProcessor& processorIn)
    : processor(processorIn),
      bridge(std::make_unique<HttpControlBridge>(*this))
{
}

ProcessorIpcBridge::~ProcessorIpcBridge()
{
    stop();
}

bool ProcessorIpcBridge::start()
{
    return bridge != nullptr && bridge->start();
}

void ProcessorIpcBridge::stop()
{
    alive->store(false);
    if (bridge)
        bridge->stop();
}

void ProcessorIpcBridge::refreshDescriptorAsync()
{
    if (!alive->load() || bridge == nullptr || !bridge->isRunning())
        return;

    auto* mm = juce::MessageManager::getInstanceWithoutCreating();
    if (mm == nullptr)
        return;

    if (mm->isThisTheMessageThread())
    {
        bridge->refreshDescriptor();
        return;
    }

    auto aliveFlag = alive;
    juce::MessageManager::callAsync([this, aliveFlag]() {
        if (aliveFlag->load() && bridge != nullptr && bridge->isRunning())
            bridge->refreshDescriptor();
    });
}

int ProcessorIpcBridge::getPort() const noexcept
{
    return bridge ? bridge->getPort() : 0;
}

const juce::String& ProcessorIpcBridge::getUuid() const noexcept
{
    static const juce::String kEmpty;
    return bridge ? bridge->getUuid() : kEmpty;
}

const juce::File& ProcessorIpcBridge::getDescriptorFile() const noexcept
{
    static const juce::File kEmpty;
    return bridge ? bridge->getDescriptorFile() : kEmpty;
}

juce::String ProcessorIpcBridge::getTrackName() const
{
    if (processor.hostTrackName.isNotEmpty())
        return processor.hostTrackName;

#if JucePlugin_Enable_ARA
    if (processor.activeModification != nullptr)
    {
        if (auto* seq = processor.araSequenceFor(processor.activeModification))
        {
            const auto seqName = juce::String(seq->getName());
            if (seqName.isNotEmpty())
                return seqName;
        }
    }
#endif

    if (auto* project = const_cast<ProcessorIpcBridge*>(this)->getActiveProject())
    {
        const auto name = project->getName();
        if (name.isNotEmpty() && name != "Untitled")
            return name;
    }

    return "PitchNet";
}

juce::String ProcessorIpcBridge::getPluginFormat() const
{
    switch (processor.wrapperType)
    {
        case juce::AudioProcessor::wrapperType_VST3:       return "VST3";
        case juce::AudioProcessor::wrapperType_AudioUnit:  return "AU";
        case juce::AudioProcessor::wrapperType_AudioUnitv3:return "AUv3";
        case juce::AudioProcessor::wrapperType_AAX:        return "AAX";
        case juce::AudioProcessor::wrapperType_Standalone: return "Standalone";
        case juce::AudioProcessor::wrapperType_VST:        return "VST";
        case juce::AudioProcessor::wrapperType_LV2:        return "LV2";
        default:
            return juce::AudioProcessor::getWrapperTypeDescription(processor.wrapperType);
    }
}

double ProcessorIpcBridge::getSampleRate() const
{
    return processor.getHostSampleRate();
}

double ProcessorIpcBridge::getBpm() const
{
    return processor.transportController.getTempoBpm();
}

double ProcessorIpcBridge::getPlayheadSec() const
{
    return processor.transportController.getPositionSeconds();
}

int ProcessorIpcBridge::getRegionCount() const
{
#if JucePlugin_Enable_ARA
    if (!processor.araRegions.empty())
        return static_cast<int>(processor.araRegions.size());
#endif

    if (auto* project = const_cast<ProcessorIpcBridge*>(this)->getActiveProject())
    {
        const auto& ranges = project->getAudioData().playbackRegionRanges;
        if (!ranges.empty())
            return static_cast<int>(ranges.size());
        if (project->getAudioData().waveform.getNumSamples() > 0 || !project->getNotes().empty())
            return 1;
    }

    return 0;
}

Project* ProcessorIpcBridge::getActiveProject()
{
    if (processor.mainComponent != nullptr)
    {
        if (auto* uiProject = processor.mainComponent->getProject())
            return uiProject;
    }

#if JucePlugin_Enable_ARA
    if (processor.activeRegionKey.isNotEmpty())
    {
        if (auto it = processor.araRegions.find(processor.activeRegionKey);
            it != processor.araRegions.end() && it->second.project != nullptr)
            return it->second.project.get();
    }
#endif

    return processor.araAnalysisProjectSnapshot.get();
}

PitchUndoManager* ProcessorIpcBridge::getActiveUndoManager()
{
#if JucePlugin_Enable_ARA
    if (processor.activeRegionKey.isNotEmpty())
    {
        if (processor.onAraUndoManagerRequested)
        {
            if (auto* manager = processor.onAraUndoManagerRequested(processor.activeRegionKey))
                return manager;
        }
        if (auto it = processor.araRegions.find(processor.activeRegionKey);
            it != processor.araRegions.end())
            return it->second.ensureUndoManager();
    }
#endif

    return processor.undoManager.get();
}

void ProcessorIpcBridge::onProjectEdited(Project& project, bool needsResynthesis)
{
    processor.updateProjectStateFromEditor(project);
    if (processor.mainComponent != nullptr)
    {
        if (auto* comp = processor.mainComponent->getComponent())
            comp->repaint();
    }

    if (needsResynthesis)
        processor.requestPluginProjectRender(project);
    else if (processor.mainComponent == nullptr)
        processor.bindRealtimeProcessorHeadless();
}

CaptureRegionResult ProcessorIpcBridge::triggerCaptureRegion(juce::int64 startSample,
                                                             juce::int64 endSample)
{
    if (startSample < 0 || endSample <= startSample)
        return {false, {}, "Invalid sample range."};

    if (auto* project = getActiveProject())
    {
        const auto& audioData = project->getAudioData();
        const int rate = audioData.sampleRate > 0
            ? audioData.sampleRate
            : static_cast<int>(std::lround(std::max(1.0, processor.getHostSampleRate())));
        const auto& recorded = audioData.originalWaveform.getNumSamples() > 0
            ? audioData.originalWaveform
            : audioData.waveform;

        if (recorded.getNumSamples() > 0 && rate > 0)
        {
            const double hostRate = processor.getHostSampleRate() > 0.0
                ? processor.getHostSampleRate()
                : static_cast<double>(rate);
            const double scale = static_cast<double>(rate) / hostRate;
            const auto localStart = static_cast<int>(std::clamp<juce::int64>(
                static_cast<juce::int64>(std::llround(static_cast<double>(startSample) * scale)),
                0,
                static_cast<juce::int64>(recorded.getNumSamples())));
            const auto localEnd = static_cast<int>(std::clamp<juce::int64>(
                static_cast<juce::int64>(std::llround(static_cast<double>(endSample) * scale)),
                static_cast<juce::int64>(localStart),
                static_cast<juce::int64>(recorded.getNumSamples())));

            if (localEnd > localStart)
            {
                const int sliceSamples = localEnd - localStart;
                juce::AudioBuffer<float> slice(recorded.getNumChannels(), sliceSamples);
                for (int ch = 0; ch < recorded.getNumChannels(); ++ch)
                    slice.copyFrom(ch, 0, recorded, ch, localStart, sliceSamples);

                const double timelineOffsetSec = static_cast<double>(startSample) / hostRate;
                processor.requestCapturedAudioAnalysis(slice, static_cast<double>(rate), timelineOffsetSec);
                return {true, "reanalysis_triggered", {}};
            }
        }
    }

    // Fallback until Spec 3 (Multi-Region Capture Manager) lands: arm capture.
    processor.startCapture();
    return {true, "capture_armed", {}};
}

} // namespace pitchnet::ipc
