#include "ProcessorIpcBridge.h"

#include "../Plugin/PluginProcessor.h"
#if JucePlugin_Enable_ARA
#include "../Plugin/ARADocumentController.h"
#include "../Plugin/PitchNetAudioModification.h"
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
    if (bridge)
        bridge->stop();
}

void ProcessorIpcBridge::refreshDescriptorAsync()
{
    if (bridge)
        bridge->refreshDescriptorAsync();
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
    {
        const juce::SpinLock::ScopedLockType lock(processor.hostTrackNameLock);
        if (processor.hostTrackName.isNotEmpty())
            return processor.hostTrackName;
    }

    auto* mm = juce::MessageManager::getInstanceWithoutCreating();
    if (mm == nullptr || !mm->isThisTheMessageThread())
        return "PitchNet";

#if JucePlugin_Enable_ARA
    if (processor.activeModification != nullptr)
    {
        if (auto* seq = processor.araSequenceFor(processor.activeModification))
        {
            const char* rawName = seq->getName();
            const auto seqName = rawName != nullptr ? juce::String::fromUTF8(rawName).trim() : juce::String();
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

double ProcessorIpcBridge::getTimelineOffsetSeconds() const
{
#if JucePlugin_Enable_ARA
    if (processor.activeModification != nullptr)
    {
        const auto span = processor.activeRegionSpanInModificationTime();
        return processor.activeRegionStartSeconds - span.first;
    }
#endif

    // Non-ARA projects are already repadded onto the host timeline (sample 0 == host 0s),
    // so adding audioData.timelineOffsetSeconds here would double-count the offset.
    return 0.0;
}

bool ProcessorIpcBridge::isInteractiveDragActive() const
{
    return processor.mainComponent != nullptr &&
           processor.mainComponent->isInteractiveDragActive();
}

juce::String ProcessorIpcBridge::getActiveRegionKey() const
{
#if JucePlugin_Enable_ARA
    return processor.activeRegionKey;
#else
    return {};
#endif
}

Project* ProcessorIpcBridge::getProjectForRegionKey(const juce::String& regionKey)
{
#if JucePlugin_Enable_ARA
    if (regionKey.isNotEmpty())
    {
        if (processor.mainComponent != nullptr &&
            processor.canvasShowsActiveAraRegion &&
            processor.activeRegionKey == regionKey)
        {
            if (auto* uiProject = processor.mainComponent->getProject())
                return uiProject;
        }
        if (auto it = processor.araRegions.find(regionKey);
            it != processor.araRegions.end() && it->second.project != nullptr)
            return it->second.project.get();
        return nullptr;
    }
#else
    juce::ignoreUnused(regionKey);
#endif
    return getActiveProject();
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

void ProcessorIpcBridge::onProjectEdited(Project& project, bool noteListChanged, bool needsResynthesis)
{
    if (processor.mainComponent != nullptr && processor.mainComponent->getProject() == &project)
        processor.mainComponent->onExternalProjectMutation(noteListChanged);

#if JucePlugin_Enable_ARA
    // Headless ARA edit: editor window is closed, so canvasShowsActiveAraRegion is false.
    // Publish directly against activeModification so REAPER ARA playback reflects edits.
    if (processor.mainComponent == nullptr &&
        !processor.canvasShowsActiveAraRegion &&
        processor.activeRegionKey.isNotEmpty() &&
        processor.activeModification != nullptr)
    {
        ++processor.araCanvasEditSerial;
        processor.stampActiveRegionSpan(project);
        if (&project != processor.araAnalysisProjectSnapshot.get())
        {
            if (processor.araAnalysisProjectSnapshot != nullptr)
                *processor.araAnalysisProjectSnapshot = project;
            else
                processor.araAnalysisProjectSnapshot = std::make_unique<Project>(project);
        }
        processor.invalidateAraAnalysisProjectJson();
        processor.publishPersistentProjectSnapshot(project);

        juce::MemoryBlock archive;
        if (processor.serializeAraRegionProject(processor.activeRegionKey, archive))
            processor.activeModification->setProjectArchive(archive.getData(), archive.getSize());

        if (needsResynthesis)
        {
            processor.requestPluginProjectRender(project, processor.activeModification);
        }
        else if (PitchNetAudioProcessor::projectHasRegionEdits(project))
        {
            const auto polyPlayback = project.isPolyphonic() ? project.getPolyphonicPlayback() : nullptr;
            static const juce::AudioBuffer<float> noAudio;
            const auto& processed = project.isPolyphonic()
                ? (polyPlayback ? *polyPlayback : noAudio)
                : project.getAudioData().waveform;
            const double processedRate = project.getAudioData().sampleRate > 0
                ? static_cast<double>(project.getAudioData().sampleRate)
                : processor.getHostSampleRate();
            if (processed.getNumSamples() > 0 && processedRate > 0.0)
            {
                processor.activeModification->setProcessedAudio(processed, processedRate, 0);
                processor.activeModification->notifyContentChanged(
                    juce::ARAContentUpdateScopes::samplesAreAffected(), true);
                for (auto* region : processor.activeModification->getPlaybackRegions())
                    if (region != nullptr)
                        region->notifyContentChanged(
                            juce::ARAContentUpdateScopes::samplesAreAffected(), true);
            }
        }
        else if (processor.activeModification->hasProcessedAudio())
        {
            processor.activeModification->clearProcessedAudio();
            processor.activeModification->notifyContentChanged(
                juce::ARAContentUpdateScopes::samplesAreAffected(), true);
            for (auto* region : processor.activeModification->getPlaybackRegions())
                if (region != nullptr)
                    region->notifyContentChanged(
                        juce::ARAContentUpdateScopes::samplesAreAffected(), true);
        }
        return;
    }
#endif

    processor.updateProjectStateFromEditor(project);

    if (needsResynthesis)
        processor.requestPluginProjectRender(project);
    else if (processor.mainComponent == nullptr)
        processor.bindRealtimeProcessorHeadless();
    else
        processor.mainComponent->bindRealtimeProcessor(processor.realtimeProcessor);
}

CaptureRegionResult ProcessorIpcBridge::triggerCaptureRegion(juce::int64 startSample,
                                                             juce::int64 endSample)
{
    if (startSample < 0 || endSample <= startSample)
        return {false, {}, "Invalid sample range."};

#if JucePlugin_Enable_ARA
    if (processor.araDocumentController != nullptr && processor.activeModification != nullptr)
    {
        juce::ARAPlaybackRegion* targetRegion = nullptr;
        for (auto* region : processor.activeModification->getPlaybackRegions<juce::ARAPlaybackRegion>())
        {
            if (region == nullptr)
                continue;
            if (processor.activeRegionSelector.isNotEmpty() &&
                pitchnetRegionSelector(*region) == processor.activeRegionSelector)
            {
                targetRegion = region;
                break;
            }
            if (targetRegion == nullptr && pitchnetRegionKey(*region) == processor.activeRegionKey)
                targetRegion = region;
        }
        if (targetRegion == nullptr)
            return {false, {}, "No active ARA playback region available for re-analysis."};

        const auto liveKey = pitchnetRegionKey(*targetRegion);
        if (processor.hasAraRegionProject(liveKey) &&
            !processor.araRegionProjectNeedsSourceHydration(liveKey))
        {
            return {false, {}, "ARA region is already analyzed; partial region re-analysis requires Spec 3."};
        }

        processor.araDocumentController->requestRegionCanvasAnalysis(targetRegion);
        return {true, "ara_reanalysis_triggered", {}};
    }
#endif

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
            const double maxLocal = static_cast<double>(recorded.getNumSamples());

            // Non-ARA recorded buffers are already padded onto the host timeline starting at sample 0.
            const double localStartD = std::clamp(static_cast<double>(startSample) * scale, 0.0, maxLocal);
            const double localEndD = std::clamp(static_cast<double>(endSample) * scale, localStartD, maxLocal);
            const int localStart = static_cast<int>(std::llround(localStartD));
            const int localEnd = static_cast<int>(std::llround(localEndD));

            if (localEnd > localStart)
            {
                const int sliceSamples = localEnd - localStart;
                juce::AudioBuffer<float> slice(recorded.getNumChannels(), sliceSamples);
                for (int ch = 0; ch < recorded.getNumChannels(); ++ch)
                    slice.copyFrom(ch, 0, recorded, ch, localStart, sliceSamples);

                const double timelineOffsetSec = (static_cast<double>(localStart) / scale) / hostRate;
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
