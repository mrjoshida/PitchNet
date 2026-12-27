#include "ProcessorIpcBridge.h"

#include "../Audio/EditorController.h"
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
      bridge(std::make_unique<HttpControlBridge>(
          *this,
          getDefaultInstancesDir(),
          /*deferInitialDescriptorPublish=*/true,
          processorIn.getInstanceUuid()))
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

juce::String ProcessorIpcBridge::getInstanceUuid() const
{
    return processor.getInstanceUuid();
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

    const juce::ScopedLock psl(processor.processorStateLock);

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
    const juce::ScopedLock psl(processor.processorStateLock);
#if JucePlugin_Enable_ARA
    int activeRegionCount = 0;
    for (const auto& entry : processor.araRegions)
    {
        const bool isLiveOnCanvas =
            (entry.first == processor.activeRegionKey &&
             processor.canvasShowsActiveAraRegion &&
             processor.mainComponent != nullptr &&
             processor.mainComponent->getProject() != nullptr);
        if (entry.second.project != nullptr || isLiveOnCanvas)
            ++activeRegionCount;
    }
    if (activeRegionCount > 0)
        return activeRegionCount;
#endif

    if (processor.multiRegionCapture)
    {
        const auto multiCount = processor.multiRegionCapture->getRegionCount();
        if (multiCount > 0)
            return static_cast<int>(multiCount);
    }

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

std::vector<CaptureRegionInfo> ProcessorIpcBridge::getCaptureRegions() const
{
    const juce::ScopedLock psl(processor.processorStateLock);
    std::vector<CaptureRegionInfo> out;
    if (!processor.multiRegionCapture)
        return out;
    const auto snaps = processor.multiRegionCapture->getRegionSnapshots();
    out.reserve(snaps.size());
    for (const auto& s : snaps)
    {
        out.push_back(CaptureRegionInfo{
            s.startSample,
            s.endSample,
            s.startSeconds,
            s.endSeconds,
            s.sampleRate,
            s.dirty,
            s.hasProcessed
        });
    }
    return out;
}

double ProcessorIpcBridge::getTimelineOffsetSeconds() const
{
    const juce::ScopedLock psl(processor.processorStateLock);
#if JucePlugin_Enable_ARA
    const bool nonRegionFallback =
        processor.mainComponent != nullptr &&
        processor.mainComponent->getProject() != nullptr &&
        !processor.canvasShowsActiveAraRegion;
    if (!nonRegionFallback && processor.activeModification != nullptr)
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
    const juce::ScopedLock psl(processor.processorStateLock);
    return processor.mainComponent != nullptr &&
           processor.mainComponent->isInteractiveDragActive();
}

bool ProcessorIpcBridge::isActiveProjectHydratedForEditing() const
{
    const juce::ScopedLock psl(processor.processorStateLock);
#if JucePlugin_Enable_ARA
    if (processor.activeRegionKey.isNotEmpty() &&
        processor.araRegionProjectNeedsSourceHydration(processor.activeRegionKey))
        return false;
#endif
    auto* project = const_cast<ProcessorIpcBridge*>(this)->getActiveProject();
    if (project == nullptr)
        return false;
    const auto& audio = project->getAudioData();
    if (project->isPolyphonic() || project->getPendingPolyphonicRestore() != nullptr)
        return project->getPolyphonicTake() != nullptr &&
               audio.waveform.getNumSamples() > 0 &&
               audio.originalWaveform.getNumSamples() > 0;
    return audio.getNumFrames() > 0 &&
           audio.waveform.getNumSamples() > 0 &&
           audio.originalWaveform.getNumSamples() > 0;
}

juce::String ProcessorIpcBridge::getActiveRegionKey() const
{
    const juce::ScopedLock psl(processor.processorStateLock);
#if JucePlugin_Enable_ARA
    if (processor.mainComponent != nullptr &&
        processor.mainComponent->getProject() != nullptr &&
        !processor.canvasShowsActiveAraRegion)
        return {};
    return processor.activeRegionKey;
#else
    return {};
#endif
}

bool ProcessorIpcBridge::isAraBound() const
{
#if JucePlugin_Enable_ARA
    return processor.isBoundToARA();
#else
    return false;
#endif
}

juce::StringArray ProcessorIpcBridge::getAraRoles() const
{
    juce::StringArray roles;
#if JucePlugin_Enable_ARA
    if (processor.isPlaybackRenderer())
        roles.add("playback");
    if (processor.isEditorRenderer())
        roles.add("editor_renderer");
    if (processor.isEditorView())
        roles.add("editor_view");
#endif
    return roles;
}

bool ProcessorIpcBridge::hasEditorOpen() const
{
    return processor.hasEditorOpenAtomic();
}

bool ProcessorIpcBridge::hasAnyHydratedProject() const
{
    const juce::ScopedLock psl(processor.processorStateLock);
    auto* mm = juce::MessageManager::getInstanceWithoutCreating();
    if (mm == nullptr || !mm->isThisTheMessageThread())
        return false;

    if (auto* active = const_cast<ProcessorIpcBridge*>(this)->getActiveProject();
        active != nullptr && isActiveProjectHydratedForEditing())
        return true;

#if JucePlugin_Enable_ARA
    for (const auto& entry : processor.araRegions)
    {
        if (entry.second.project == nullptr)
            continue;
        if (processor.araRegionProjectNeedsSourceHydration(entry.first))
            continue;
        const auto& audio = entry.second.project->getAudioData();
        const bool isHydrated =
            (entry.second.project->isPolyphonic() ||
             entry.second.project->getPendingPolyphonicRestore() != nullptr)
            ? (entry.second.project->getPolyphonicTake() != nullptr &&
               audio.waveform.getNumSamples() > 0 &&
               audio.originalWaveform.getNumSamples() > 0)
            : (audio.getNumFrames() > 0 &&
               audio.waveform.getNumSamples() > 0 &&
               audio.originalWaveform.getNumSamples() > 0);
        if (isHydrated)
            return true;
    }
#endif
    return false;
}

juce::String ProcessorIpcBridge::getInstanceRole() const
{
    const juce::ScopedLock psl(processor.processorStateLock);
#if JucePlugin_Enable_ARA
    if (processor.isBoundToARA() &&
        processor.isPlaybackRenderer() &&
        !processor.isEditorView() &&
        !processor.isEditorRenderer() &&
        processor.mainComponent == nullptr &&
        !hasAnyHydratedProject())
    {
        return "ara_playback_stub";
    }
#endif
    return "primary";
}

bool ProcessorIpcBridge::shouldPublishDescriptor() const
{
    return getInstanceRole() != "ara_playback_stub";
}

Project* ProcessorIpcBridge::getProjectForRegionKey(const juce::String& regionKey)
{
    const juce::ScopedLock psl(processor.processorStateLock);
#if JucePlugin_Enable_ARA
    if (regionKey.isNotEmpty())
    {
        if (processor.araRegionProjectNeedsSourceHydration(regionKey))
            return nullptr;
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
    const juce::ScopedLock psl(processor.processorStateLock);
    if (processor.mainComponent != nullptr)
    {
        if (auto* uiProject = processor.mainComponent->getProject())
            return uiProject;
    }

#if JucePlugin_Enable_ARA
    const bool hasAraContext =
        processor.activeRegionKey.isNotEmpty() || !processor.araRegions.empty();
    const bool hasNonAraMultiRegions =
        processor.multiRegionCapture &&
        processor.multiRegionCapture->getRegionCount() > 0;
    if ((processor.araDocumentController != nullptr || processor.activeRegionKey.isNotEmpty()) &&
        (hasAraContext || !hasNonAraMultiRegions))
    {
        if (processor.regionCanvasAnalysisPending.load() || processor.activeRegionKey.isEmpty())
            return nullptr;
        if (auto it = processor.araRegions.find(processor.activeRegionKey);
            it != processor.araRegions.end() && it->second.project != nullptr)
            return it->second.project.get();
        return nullptr;
    }
#endif

    return processor.araAnalysisProjectSnapshot.get();
}

PitchUndoManager* ProcessorIpcBridge::getActiveUndoManager()
{
    const juce::ScopedLock psl(processor.processorStateLock);
#if JucePlugin_Enable_ARA
    const bool nonRegionFallback =
        processor.mainComponent != nullptr &&
        processor.mainComponent->getProject() != nullptr &&
        !processor.canvasShowsActiveAraRegion;
    if (!nonRegionFallback && processor.activeRegionKey.isNotEmpty())
    {
        if (processor.onAraUndoManagerRequested)
        {
            if (auto* manager = processor.onAraUndoManagerRequested(processor.activeRegionKey))
                return manager;
        }
        if (auto* sequence = processor.araSequenceFor(processor.activeModification))
        {
            const auto trackKey = juce::String::toHexString(
                static_cast<juce::int64>(reinterpret_cast<std::uintptr_t>(sequence)));
            if (auto* manager = processor.getTrackUndoManager(trackKey))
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
    bool matchedMain = false;
    {
        const juce::ScopedLock psl(processor.processorStateLock);
        if (processor.mainComponent != nullptr && processor.mainComponent->getProject() == &project)
        {
            processor.mainComponent->onExternalProjectMutation(noteListChanged);
            matchedMain = true;
        }
    }
    if (matchedMain)
    {
        processor.updateProjectStateFromEditor(project);
        if (needsResynthesis)
            processor.requestPluginProjectRender(project);
        else if (processor.mainComponent != nullptr)
            processor.mainComponent->bindRealtimeProcessor(processor.realtimeProcessor);
        processor.publishGhostNoteSummary();
        return;
    }

#if JucePlugin_Enable_ARA
    bool handledOwnerRegion = false;
    PitchNetAudioModification* modToNotify = nullptr;
    enum class AraRenderAction { none, active, target };
    AraRenderAction renderAction = AraRenderAction::none;
    PitchNetAudioModification* renderTargetMod = nullptr;
    {
        const juce::ScopedLock psl(processor.processorStateLock);
        juce::String ownerRegionKey;
        for (const auto& entry : processor.araRegions)
        {
            if (entry.second.project.get() == &project)
            {
                ownerRegionKey = entry.first;
                break;
            }
        }

        if (ownerRegionKey.isNotEmpty())
        {
            handledOwnerRegion = true;
            if (processor.araRegionProjectNeedsSourceHydration(ownerRegionKey))
                return;

            PitchNetAudioModification* ownerMod = nullptr;
            if (ownerRegionKey == processor.activeRegionKey && processor.activeModification != nullptr)
            {
                ownerMod = processor.activeModification;
            }
            else if (processor.araDocumentController != nullptr)
            {
                if (auto* doc = processor.araDocumentController->getDocument())
                {
                    for (auto* source : doc->getAudioSources<juce::ARAAudioSource>())
                    {
                        if (source == nullptr)
                            continue;
                        for (auto* mod : source->getAudioModifications())
                        {
                            auto* pitchMod = dynamic_cast<PitchNetAudioModification*>(mod);
                            if (pitchMod != nullptr && pitchnetModificationKey(*pitchMod) == ownerRegionKey)
                            {
                                ownerMod = pitchMod;
                                break;
                            }
                        }
                        if (ownerMod != nullptr)
                            break;
                    }
                }
            }

            const bool isActiveRegion =
                (ownerRegionKey == processor.activeRegionKey &&
                 ownerMod != nullptr &&
                 ownerMod == processor.activeModification);

            if (isActiveRegion)
            {
                ++processor.araCanvasEditSerial;
                if (auto it = processor.araRegions.find(ownerRegionKey);
                    it != processor.araRegions.end())
                    it->second.lastEditEpoch = PitchNetAudioProcessor::nextAraEditEpoch();
                processor.stampActiveRegionSpan(project);
                if (&project != processor.araAnalysisProjectSnapshot.get())
                    processor.araAnalysisProjectSnapshot = std::make_unique<Project>(project);
                processor.updateHeadlessAudioSnapshot(processor.araAnalysisProjectSnapshot.get());
                processor.invalidateAraAnalysisProjectJson();
                processor.publishPersistentProjectSnapshot(project);
            }
            else if (auto it = processor.araRegions.find(ownerRegionKey);
                     it != processor.araRegions.end())
            {
                it->second.lastEditEpoch = PitchNetAudioProcessor::nextAraEditEpoch();
            }

            if (ownerMod != nullptr)
            {
                juce::MemoryBlock archive;
                if (processor.serializeAraRegionProject(ownerRegionKey, archive))
                    ownerMod->setProjectArchive(archive.getData(), archive.getSize());

                if (needsResynthesis)
                {
                    renderAction = isActiveRegion ? AraRenderAction::active : AraRenderAction::target;
                    renderTargetMod = ownerMod;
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
                        ownerMod->setProcessedAudio(processed, processedRate, 0);
                        modToNotify = ownerMod;
                    }
                }
                else if (ownerMod->hasProcessedAudio())
                {
                    ownerMod->clearProcessedAudio();
                    modToNotify = ownerMod;
                }
            }
        }
    }

    if (handledOwnerRegion)
    {
        if (modToNotify != nullptr)
        {
            modToNotify->notifyContentChanged(
                juce::ARAContentUpdateScopes::samplesAreAffected(), true);
            for (auto* region : modToNotify->getPlaybackRegions())
                if (region != nullptr)
                    region->notifyContentChanged(
                        juce::ARAContentUpdateScopes::samplesAreAffected(), true);
        }
        if (renderAction == AraRenderAction::active)
            processor.requestPluginProjectRender(project, nullptr, /*forceActiveAraRegion=*/true);
        else if (renderAction == AraRenderAction::target && renderTargetMod != nullptr)
            processor.requestPluginProjectRender(project, renderTargetMod);
        processor.publishGhostNoteSummary();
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
    processor.publishGhostNoteSummary();
}

CaptureRegionResult ProcessorIpcBridge::triggerCaptureRegion(juce::int64 startSample,
                                                             juce::int64 endSample)
{
    const juce::ScopedLock psl(processor.processorStateLock);
    if (startSample < 0 || endSample <= startSample)
        return {false, {}, "Invalid sample range."};
    if (isInteractiveDragActive())
        return {false, {}, "Cannot trigger capture while an interactive edit is in progress."};

#if JucePlugin_Enable_ARA
    if ((processor.araDocumentController != nullptr || processor.isARAModeActive()) &&
        (processor.activeModification != nullptr || !processor.araRegions.empty()))
    {
        if (processor.activeModification == nullptr)
            return {false, {}, "No active ARA playback region available for re-analysis."};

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
            return {false, {}, "ARA region is already analyzed; partial region re-analysis is non-ARA only."};
        }

        if (processor.araDocumentController == nullptr)
            return {false, {}, "ARA document controller is unavailable."};

        if (!processor.araDocumentController->requestRegionCanvasAnalysis(targetRegion, &processor))
            return {false, {}, "ARA region re-analysis could not be triggered (host editing, worker busy, or samples unavailable)."};
        return {true, "ara_reanalysis_triggered", {}};
    }

    if (processor.isPlaybackRenderer())
        return {false, {}, "Cannot arm non-ARA capture on an ARA playback renderer."};
#endif

    const double hostSrRaw = processor.getHostSampleRate();
    const double hostRate =
        (std::isfinite(hostSrRaw) && hostSrRaw >= 8000.0 && hostSrRaw <= 384000.0)
            ? hostSrRaw
            : 44100.0;
    const auto maxTimelineHost = static_cast<juce::int64>(
        std::llround(hostRate * 3600.0 * 24.0));
    if (endSample > maxTimelineHost)
        return {false, {}, "Requested sample range exceeds maximum timeline length."};
    const auto maxSpanHost = static_cast<juce::int64>(
        std::llround(hostRate * PitchNetAudioProcessor::MAX_CAPTURE_SECONDS));
    if (endSample - startSample > maxSpanHost)
        return {false, {}, "Requested sample range exceeds maximum capture length."};

    const double capSrRaw = processor.multiRegionCapture ? processor.multiRegionCapture->getSampleRate() : hostRate;
    const double capRate = (std::isfinite(capSrRaw) && capSrRaw > 0.0) ? capSrRaw : hostRate;
    const double hostToCap = capRate / hostRate;
    const auto capStart = static_cast<std::int64_t>(std::llround(static_cast<double>(startSample) * hostToCap));
    auto capEnd = static_cast<std::int64_t>(std::llround(static_cast<double>(endSample) * hostToCap));
    if (capStart < 0 || capEnd <= capStart)
        return {false, {}, "Requested sample range could not be represented safely."};
    if (processor.multiRegionCapture)
    {
        const auto maxSpanCap = processor.multiRegionCapture->getMaxTotalCapturedSamples();
        if (maxSpanCap > 0 && (capEnd - capStart) == maxSpanCap + 1 &&
            (endSample - startSample) <= maxSpanHost)
        {
            capEnd = capStart + maxSpanCap;
        }
        if (maxSpanCap > 0 && (capEnd - capStart) > maxSpanCap)
            return {false, {}, "Requested sample range exceeds maximum capture length."};
    }

    if (processor.isCaptureArmed())
        return {false, {}, "Cannot trigger capture or re-analysis while capture is already armed."};

    if (processor.multiRegionCapture &&
        processor.multiRegionCapture->hasRegionIntersecting(capStart, capEnd))
    {
        constexpr double kMaxContiguousAnalysisSamples = 86400000.0; // ~30 min @ 48 kHz
        bool anyWithinCeiling = false;
        for (const auto& snap : processor.multiRegionCapture->getRegionSnapshots())
        {
            if (snap.startSample < capEnd && snap.endSample > capStart &&
                std::isfinite(snap.endSeconds) &&
                snap.endSeconds * static_cast<double>(SAMPLE_RATE) <= kMaxContiguousAnalysisSamples)
            {
                anyWithinCeiling = true;
                break;
            }
        }
        if (!anyWithinCeiling)
            return {false, {}, "Requested region exceeds the 30-minute contiguous analysis ceiling."};

        processor.multiRegionCapture->markRangeDirty(capStart, capEnd);
        processor.enqueueDirtyCaptureRegions(0.0);
        processor.pumpDirtyCaptureRegionQueue();
        return {true, "reanalysis_triggered", {}};
    }

    const bool hasMultiRegions =
        processor.multiRegionCapture && processor.multiRegionCapture->getRegionCount() > 0;
    if (!hasMultiRegions)
    {
        if (auto* project = getActiveProject())
        {
            const auto& audioData = project->getAudioData();
            const auto take = project->getPolyphonicTake();
            const bool usePolySource = take != nullptr && take->source.getNumSamples() > 0;
            const double rateD =
                (usePolySource && std::isfinite(take->sourceRate) && take->sourceRate > 0.0)
                    ? take->sourceRate
                    : (audioData.sampleRate > 0
                           ? static_cast<double>(audioData.sampleRate)
                           : std::max(1.0, std::round(hostRate)));
            const auto& recorded = usePolySource
                ? take->source
                : (audioData.originalWaveform.getNumSamples() > 0
                    ? audioData.originalWaveform
                    : audioData.waveform);

            if (recorded.getNumSamples() > 0 && std::isfinite(rateD) && rateD > 0.0)
            {
                const double scale = rateD / hostRate;
                if (!std::isfinite(scale) || scale <= 0.0)
                    return {false, {}, "Invalid sample rate configuration."};
                const double maxLocal = static_cast<double>(recorded.getNumSamples());

                // Non-ARA recorded buffers are already padded onto the host timeline starting at sample 0.
                const double localStartD = std::clamp(static_cast<double>(startSample) * scale, 0.0, maxLocal);
                const double localEndD = std::clamp(static_cast<double>(endSample) * scale, localStartD, maxLocal);
                if (!std::isfinite(localStartD) || !std::isfinite(localEndD))
                    return {false, {}, "Requested sample range could not be represented safely."};
                const int localStart = static_cast<int>(std::llround(localStartD));
                const int localEnd = static_cast<int>(std::llround(localEndD));

                if (localEnd > localStart)
                {
                    if (processor.araAnalysisController && processor.araAnalysisController->isLoading())
                        return {false, {}, "Analysis is already in progress."};

                    const int sliceSamples = localEnd - localStart;
                    const double localStartSec =
                        static_cast<double>(localStart) / rateD;
                    constexpr double kMaxContiguousAnalysisSamples = 86400000.0;
                    const double estEndSamples =
                        localStartSec * static_cast<double>(SAMPLE_RATE) +
                        (static_cast<double>(sliceSamples) * static_cast<double>(SAMPLE_RATE) / rateD);
                    if (!std::isfinite(estEndSamples) ||
                        estEndSamples > kMaxContiguousAnalysisSamples)
                    {
                        return {false, {}, "Requested region exceeds the 30-minute contiguous analysis ceiling."};
                    }

                    juce::AudioBuffer<float> slice(recorded.getNumChannels(), sliceSamples);
                    for (int ch = 0; ch < recorded.getNumChannels(); ++ch)
                        slice.copyFrom(ch, 0, recorded, ch, localStart, sliceSamples);

                    // Re-analyze the sub-range directly into the legacy project without
                    // populating multiRegionCapture (which would switch playback sparse
                    // and silence samples outside the sub-range).
                    processor.requestCapturedAudioAnalysis(slice, rateD,
                                                           localStartSec);
                    return {true, "reanalysis_triggered", {}};
                }
                return {false, {}, "Requested range lies outside the existing non-ARA project."};
            }
        }
    }

    if (!processor.startCaptureRange(capStart, capEnd))
        return {false, {}, "Could not arm targeted capture range."};
    return {true, "capture_armed", {}};
}

} // namespace pitchnet::ipc
