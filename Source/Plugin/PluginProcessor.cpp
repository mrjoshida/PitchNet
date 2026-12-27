#include "PluginProcessor.h"
#include "../Utils/AudioResampler.h"
#include "../Audio/BreathSibilanceAnalysis.h"
#include "../Audio/EditorController.h"
#include "../Undo/PitchUndoManager.h"
#include "../Models/ProjectModificationRanges.h"
#include "../Models/PolyphonicTake.h"
#include "../Models/ProjectSerializer.h"
#include "../Models/ProjectTimelineOffset.h"
#include "../UI/IMainView.h"
#include "../Utils/Localization.h"
#include "../UI/Main/SettingsManager.h"
#include "../Utils/Constants.h"
#include "../Utils/MelSpectrogram.h"
#include "../Utils/OnnxRuntime.h"
#include "../Utils/OnnxRuntimeLoader.h"
#include "ARADocumentController.h"
#include "AraDiagnostics.h"
#include "CaptureDiagnostics.h"
#include "../IPC/ProcessorIpcBridge.h"
#include "PitchNetAudioModification.h"
#include "PluginEditor.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {
// Background ARA controllers have no MainComponent to configure them, so they
// would otherwise keep EditorController's CPU default and ignore the user's
// device setting.
// Reads (and on first run may write) the config file: message thread only,
// never the audio thread.
std::unique_ptr<EditorController> makeAnalysisController() {
  auto controller = std::make_unique<EditorController>(false);
  // Each clip is analysed in its own mode (the classifier's): vocal or
  // polyphonic.
  controller->setPolyphonicAnalysisEnabled(true);
  SettingsManager settings;
  controller->setDeviceConfig(settings.getDevice(), settings.getGPUDeviceId());
  if (auto *vocoder = controller->getVocoder()) {
    vocoder->setExecutionDevice(settings.getDevice());
    vocoder->setExecutionDeviceId(settings.getGPUDeviceId());
    vocoder->setAppleComputeMode(settings.getAppleComputeMode());
  }
  return controller;
}

// The project is stored in modification time and spans the whole modification.
// A region move must therefore change only which span is highlighted - never
// timelineOffsetSeconds, which would pad the synthesised waveform with leading
// silence and shift every published sample.
void stampSpanInModificationTime(Project &project,
                                 juce::int64 startSampleInModification,
                                 double lengthSeconds,
                                 double modificationRate) {
  auto &audioData = project.getAudioData();
  audioData.timelineOffsetSeconds = 0.0;
  if (modificationRate <= 0.0 || lengthSeconds <= 0.0) {
    audioData.playbackRegionRanges.clear();
    return;
  }

  const double start =
      static_cast<double>(startSampleInModification) / modificationRate;

  // Clamp to the audio that actually exists. The span marks which part of the
  // modification this region covers; it must never claim content past the end
  // of the take, because consumers size the canvas and the render from it. A
  // span reaching beyond the audio grows the rendered waveform by the excess,
  // which then publishes as leading silence and compounds on every edit.
  const double duration = audioData.getDuration();
  double end = start + lengthSeconds;
  if (duration > 0.0)
    end = std::min(end, duration);
  if (end <= start) {
    audioData.playbackRegionRanges.clear();
    return;
  }
  audioData.playbackRegionRanges = {{start, end}};
}

#if JucePlugin_Enable_ARA
void stampRegionSpanInModificationTime(Project &project,
                                       juce::ARAPlaybackRegion *region) {
  auto *modification = region != nullptr ? region->getAudioModification()
                                         : nullptr;
  auto *source = modification != nullptr ? modification->getAudioSource()
                                         : nullptr;
  stampSpanInModificationTime(
      project,
      region != nullptr ? region->getStartInAudioModificationSamples() : 0,
      region != nullptr ? std::max(0.0, region->getEndInPlaybackTime() -
                                            region->getStartInPlaybackTime())
                        : 0.0,
      source != nullptr ? source->getSampleRate() : 0.0);
}
#endif // JucePlugin_Enable_ARA
} // namespace

namespace {
constexpr std::uint32_t kPluginStateMagic = 0x504E5053u; // PNPS
constexpr int kPluginStateBinaryVersion = 1;
// Optional trailer after the project archive: a captured take whose analysis
// had not finished when the host asked for state. Readers that predate it stop
// after the archive and ignore it, so the envelope version is unchanged.
constexpr std::uint32_t kPendingCaptureTakeMagic = 0x504E544Bu; // PNTK
constexpr int kPendingCaptureTakeVersion = 1;

bool writeStateString(juce::OutputStream &out, const juce::String &text) {
  const auto bytes = text.getNumBytesAsUTF8();
  return out.writeInt64(static_cast<juce::int64>(bytes)) &&
         out.write(text.toRawUTF8(), bytes);
}

juce::String readStateString(juce::InputStream &in) {
  const auto bytes = in.readInt64();
  if (bytes < 0 || bytes > std::numeric_limits<int>::max())
    return {};

  juce::MemoryBlock data(static_cast<size_t>(bytes));
  if (bytes > 0 && in.read(data.getData(), static_cast<int>(bytes)) != bytes)
    return {};

  return juce::String(
      juce::CharPointer_UTF8(static_cast<const char *>(data.getData())),
      static_cast<size_t>(bytes));
}

#if JucePlugin_Enable_ARA
// Bring synthesized output back to the persistent region Project without
// replacing the Project, its note vector, or the F0 vectors referenced by undo
// actions. Analysis/edit data remains authoritative in the persistent object.
void mergeRenderedState(Project &target, const Project &rendered) {
  auto &targetAudio = target.getAudioData();
  const auto &renderedAudio = rendered.getAudioData();
  targetAudio.waveform.makeCopyOf(renderedAudio.waveform);
  if (rendered.isPolyphonic())
    target.setPolyphonicPlayback(rendered.getPolyphonicPlayback());
  targetAudio.timelineOffsetSeconds = renderedAudio.timelineOffsetSeconds;
  targetAudio.playbackRegionRanges = renderedAudio.playbackRegionRanges;

  auto &targetNotes = target.getNotes();
  const auto &renderedNotes = rendered.getNotes();
  if (targetNotes.size() == renderedNotes.size()) {
    for (size_t i = 0; i < targetNotes.size(); ++i) {
      const auto &renderedNote = renderedNotes[i];
      targetNotes[i].setRenderedEdit(renderedNote.hasRenderedEdit());
      targetNotes[i].setSynthDirty(renderedNote.isSynthDirty());
    }
  }
}

// Some AAX hosts deactivate an effect as soon as a rendered block contains an
// invalid or out-of-range sample. Keep this as the final ARA handoff so it
// covers both normal preview and temporary drag-audition output.
void sanitiseARAOutput(juce::AudioBuffer<float> &buffer) noexcept {
  for (int channel = 0; channel < buffer.getNumChannels(); ++channel) {
    auto *samples = buffer.getWritePointer(channel);
    for (int sample = 0; sample < buffer.getNumSamples(); ++sample) {
      const float value = samples[sample];
      samples[sample] = std::isfinite(value)
                            ? juce::jlimit(-1.0f, 1.0f, value)
                            : 0.0f;
    }
  }
}

bool projectAppearsToCoverRegion(const Project &project, double regionStart,
                                 double regionEnd) {
  const auto &audioData = project.getAudioData();
  if (audioData.f0.empty() && !project.isPolyphonic())
    return false;

  constexpr double epsilon = 1.0e-3;
  if (std::abs(audioData.timelineOffsetSeconds - regionStart) <= epsilon)
    return true;

  for (const auto &[start, end] : audioData.playbackRegionRanges)
    if (std::abs(start - regionStart) <= epsilon &&
        std::abs(end - regionEnd) <= epsilon)
      return true;

  return false;
}

bool projectHasRestorableAnalysisData(const Project &project) {
  // A polyphonic take's analysis is the engine's: no pitch curve. One read
  // from an archive holds its saved notes until the source hydrates it.
  if (project.isPolyphonic() || project.getPendingPolyphonicRestore() != nullptr)
    return true;
  const auto &audioData = project.getAudioData();
  // Host-backed ARA region archives contain the analysis/edit shell but omit
  // project-level audio and mel buffers. Those are rebuilt from the ARA source
  // plus the processed-region render before the project becomes editable.
  if (audioData.f0.empty())
    return false;

  const int f0Size = static_cast<int>(audioData.f0.size());
  for (const auto &note : project.getNotes()) {
    if (note.getStartFrame() < 0 || note.getEndFrame() > f0Size)
      return false;
  }

  return true;
}

bool isPolyphonicProject(const Project &project) {
  return project.isPolyphonic() || project.getPendingPolyphonicRestore() != nullptr;
}

// Whether a project has what it needs from the host source to be shown and
// edited: the waveforms, and the mel spectrogram (vocal) or the take
// (polyphonic, possibly still being restored).
bool projectHasSourceData(const Project &project) {
  const auto &audioData = project.getAudioData();
  if (audioData.waveform.getNumSamples() <= 0 ||
      audioData.originalWaveform.getNumSamples() <= 0)
    return false;
  if (isPolyphonicProject(project))
    return project.getPolyphonicTake() != nullptr;
  return !audioData.melSpectrogram.empty();
}

// archivedRegionKeyForLiveKey() lived here to bridge the two key families.
// There is one family now - the modification's live key - so every caller that
// tried the live slot and then the archived one collapses to a single lookup.

bool clearProcessedRegionAudio(PitchNetAudioModification *modification) {
  if (modification == nullptr)
    return false;

  const bool cleared = modification->hasProcessedAudio();
  modification->clearProcessedAudio();
  return cleared;
}
#endif
} // namespace

// ============================================================================
// Parameter Layout
// ============================================================================

juce::AudioProcessorValueTreeState::ParameterLayout
PitchNetAudioProcessor::createParameterLayout() {
  std::vector<std::unique_ptr<juce::RangedAudioParameter>> params;

  // Bypass — standard host bypass
  params.push_back(std::make_unique<juce::AudioParameterBool>(
      juce::ParameterID{PARAM_BYPASS, 1}, "Bypass", false));

  // Output Gain — post-processing volume in dB
  params.push_back(std::make_unique<juce::AudioParameterFloat>(
      juce::ParameterID{PARAM_OUTPUT_GAIN, 1}, "Output Gain",
      juce::NormalisableRange<float>(-24.0f, 12.0f, 0.1f), 0.0f));

  // Dry/Wet — blend between original and processed (0-100%)
  params.push_back(std::make_unique<juce::AudioParameterFloat>(
      juce::ParameterID{PARAM_DRY_WET, 1}, "Dry/Wet",
      juce::NormalisableRange<float>(0.0f, 100.0f, 0.1f), 100.0f));

  // Global Pitch Offset — semitone shift applied to entire project
  params.push_back(std::make_unique<juce::AudioParameterFloat>(
      juce::ParameterID{PARAM_PITCH_OFFSET, 1}, "Pitch Offset",
      juce::NormalisableRange<float>(-24.0f, 24.0f, 0.01f), 0.0f));

  // Formant Shift — formant preservation shift in semitones
  params.push_back(std::make_unique<juce::AudioParameterFloat>(
      juce::ParameterID{PARAM_FORMANT_SHIFT, 1}, "Formant Shift",
      juce::NormalisableRange<float>(-12.0f, 12.0f, 0.01f), 0.0f));

  return {params.begin(), params.end()};
}

// ============================================================================
// Constructor / Destructor
// ============================================================================

PitchNetAudioProcessor::PitchNetAudioProcessor()
#ifndef JucePlugin_PreferredChannelConfigurations
    : AudioProcessor(
          BusesProperties()
              .withInput("Input", juce::AudioChannelSet::stereo(), true)
              .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
#else
    :
#endif
      apvts(*this, nullptr, "PitchNetParameters", createParameterLayout()) {
  // The standalone app does this at startup; a plug-in instance has no such
  // entry point, so the saved (or system) language is applied here instead.
  Localization::loadFromSettings();

  OnnxRuntimeLoader::ensureLoadedFromLocalDirectory();

  juce::String onnxRuntimeError;
  if (!OnnxRuntime::initialise(&onnxRuntimeError))
  {
    DBG("PitchNet: failed to initialise ONNX Runtime: " + onnxRuntimeError);
    jassertfalse;
  }

  // Cache raw parameter pointers for lock-free audio-thread access
  bypassParamValue = apvts.getRawParameterValue(PARAM_BYPASS);
  outputGainParamValue = apvts.getRawParameterValue(PARAM_OUTPUT_GAIN);
  dryWetParamValue = apvts.getRawParameterValue(PARAM_DRY_WET);
  pitchOffsetParamValue = apvts.getRawParameterValue(PARAM_PITCH_OFFSET);
  formantShiftParamValue = apvts.getRawParameterValue(PARAM_FORMANT_SHIFT);
  araAnalysisController = makeAnalysisController();
  undoManager = std::make_unique<PitchUndoManager>(100);
#if JucePlugin_Enable_ARA
  araRegistration = std::make_shared<AraProcessorRegistration>();
  araRegistration->processor = this;
#endif
  lifetimeGate = std::make_shared<ProcessorLifetimeGate>();
  lifetimeGate->owner = this;
  captureTakeLauncher.callback = [gate = lifetimeGate] {
    if (!gate || !gate->alive.load(std::memory_order_acquire))
      return;
    std::lock_guard<std::mutex> execLock(gate->execMutex);
    if (!gate->alive.load(std::memory_order_acquire) || gate->owner == nullptr)
      return;
    gate->owner->handleCaptureTakeLauncher();
  };
  hostUiSyncUpdater.callback = [gate = lifetimeGate] {
    if (!gate || !gate->alive.load(std::memory_order_acquire))
      return;
    std::lock_guard<std::mutex> execLock(gate->execMutex);
    if (!gate->alive.load(std::memory_order_acquire) || gate->owner == nullptr)
      return;
    auto *self = gate->owner;
    const juce::ScopedLock psl(self->processorStateLock);
    auto state = self->hostUiSyncState;
    const bool doPos =
        state->posPending.exchange(false, std::memory_order_acq_rel);
    const bool doStop =
        state->stoppedPending.exchange(false, std::memory_order_acq_rel);
    if (self->mainComponent != nullptr) {
      if (doPos)
        self->mainComponent->updatePlaybackPosition(
            state->latestSeconds.load(std::memory_order_acquire));
      if (doStop)
        self->mainComponent->notifyHostStopped();
    }
  };
  paramSyncUpdater.callback = [gate = lifetimeGate] {
    if (!gate || !gate->alive.load(std::memory_order_acquire))
      return;
    std::unique_lock<std::mutex> execLock(gate->execMutex);
    if (!gate->alive.load(std::memory_order_acquire) || gate->owner == nullptr)
      return;
    auto *self = gate->owner;
    auto syncState = self->paramSyncState;
    syncState->pending.store(false, std::memory_order_release);
    if (!syncState->needsResynth.exchange(false, std::memory_order_acq_rel))
      return;
    juce::Component::SafePointer<juce::Component> safeView;
    {
      const juce::ScopedLock psl(self->processorStateLock);
      if (self->mainComponent == nullptr)
        return;
      auto *project = self->mainComponent->getProject();
      if (project == nullptr)
        return;
      const float po = syncState->pitchOffset.load(std::memory_order_acquire);
      const float fs = syncState->formantShift.load(std::memory_order_acquire);
      bool changed = false;
      if (std::abs(project->getGlobalPitchOffset() - po) > 0.001f) {
        project->setGlobalPitchOffset(po);
        changed = true;
      }
      if (std::abs(project->getFormantShift() - fs) > 0.001f) {
        project->setFormantShift(fs);
        changed = true;
      }
      if (changed)
        safeView = self->mainComponent->getComponent();
    }
    execLock.unlock();
    if (auto *v = dynamic_cast<IMainView *>(safeView.getComponent()))
      v->triggerResynthesis();
  };
  captureDrainTimer.callback = [gate = lifetimeGate] {
    if (!gate || !gate->alive.load(std::memory_order_acquire))
      return;
    std::lock_guard<std::mutex> execLock(gate->execMutex);
    if (!gate->alive.load(std::memory_order_acquire) || gate->owner == nullptr)
      return;
    auto *self = gate->owner;
    self->handleCaptureTakeLauncher();
    if (!self->shouldKeepCaptureDrainTimerRunning()) {
      self->captureDrainTimer.stopTimer();
    }
  };
  ghostPublishTarget = std::make_shared<GhostPublishTarget>();
  ghostPublishTarget->owner = this;
  ipcBridge = std::make_unique<pitchnet::ipc::ProcessorIpcBridge>(*this);
  ipcBridge->start();
  CAPTURE_DIAG("processor created this=" + CAPTURE_DIAG_ID(this) + " host=" +
               juce::PluginHostType().getHostDescription() + " wrapper=" +
               juce::AudioProcessor::getWrapperTypeDescription(wrapperType));
}

// Destructor is defined at the bottom of this file, after ARADocumentController.h
// is included, so the ARA build can detach the document-controller binding.

// ============================================================================
// AudioProcessor Info
// ============================================================================

const juce::String PitchNetAudioProcessor::getName() const {
  return JucePlugin_Name;
}

void PitchNetAudioProcessor::updateTrackProperties(
    const TrackProperties &properties) {
  juce::String nameCopy;
  std::optional<juce::Colour> colourCopy;
  bool changed = false;
  if (properties.name.has_value() || properties.colourARGB.has_value()) {
    bool nameChanged = false;
    bool colourChanged = false;
    {
      const juce::SpinLock::ScopedLockType lock(hostTrackNameLock);
      if (properties.name.has_value() && hostTrackName != *properties.name) {
        hostTrackName = *properties.name;
        nameChanged = true;
      }
      if (properties.colourARGB.has_value()) {
        const juce::Colour col(*properties.colourARGB);
        const std::optional<juce::Colour> nextColour =
            col.getAlpha() > 0 ? std::optional<juce::Colour>(col.withAlpha(1.0f))
                               : std::nullopt;
        if (hostTrackColour != nextColour) {
          hostTrackColour = nextColour;
          colourChanged = true;
        }
      }
      nameCopy = hostTrackName;
      colourCopy = hostTrackColour;
      changed = nameChanged || colourChanged;
    }
    if (changed) {
      const bool hadSnapshot =
          pitchnet::ghost::SharedNoteSummaryBus::getInstance().updateTrackMetadata(
              instanceUuid, nameCopy, colourCopy);
      if (!hadSnapshot || (nameChanged && nameCopy.isEmpty()))
        publishGhostNoteSummaryAsync();
    }
    if (nameChanged && ipcBridge)
      ipcBridge->refreshDescriptorAsync();
  }
}

bool PitchNetAudioProcessor::acceptsMidi() const {
#if JucePlugin_WantsMidiInput
  return true;
#else
  return false;
#endif
}

bool PitchNetAudioProcessor::producesMidi() const {
#if JucePlugin_ProducesMidiOutput
  return true;
#else
  return false;
#endif
}

bool PitchNetAudioProcessor::isMidiEffect() const {
#if JucePlugin_IsMidiEffect
  return true;
#else
  return false;
#endif
}

#if JucePlugin_Enable_ARA
juce::AudioProcessorARAExtension *
PitchNetAudioProcessor::getARAClientExtensions() {
  return this;
}
#endif

// ============================================================================
// Prepare / Release
// ============================================================================

void PitchNetAudioProcessor::prepareToPlay(double sampleRate,
                                            int samplesPerBlock) {
  CAPTURE_DIAG("prepareToPlay this=" + CAPTURE_DIAG_ID(this) +
               " sr=" + juce::String(sampleRate) +
               " block=" + juce::String(samplesPerBlock) +
               " nonRealtime=" + juce::String((int)isNonRealtime()) +
               " state=" + captureDiagStateName(multiRegionCapture->getState()) +
               " regions=" +
               juce::String(static_cast<int>(multiRegionCapture->getRegionCount())) +
               " editor=" + juce::String((int)(mainComponent != nullptr)));
  // Re-activation in the middle of a take means the host stopped. Finish the
  // take at the rate it was recorded at instead of letting prepare() below
  // discard it and silently re-arm.
  bool anyFinalizedInPrepare = false;
  bool anyTargetedInPrepare = false;
  bool needDisarmUi = false;

  // Non-ARA multi-region capture manager. Run prepare() before updating
  // hostSampleRate or realtimeProcessor so a 50ms timeout never leaves them
  // mismatched, and resize scratch buffers while audio is quiesced.
  bool preparedOk = false;
  bool rateChanged = false;
  double prevCapRate = 0.0;
  {
    const juce::ScopedLock cl(captureControlLock);
    bool adoptedTargeted = false;
    const bool adoptedFinalized = adoptFinalizedCaptureTake(&adoptedTargeted);
    bool finalizedTargeted = false;
    bool finalizedInPrepare = false;
    if (multiRegionCapture &&
        multiRegionCapture->getState() ==
            pitchnet::capture::CaptureState::Capturing) {
      if (multiRegionCapture->finalizeCapture(&finalizedTargeted)) {
        finalizedInPrepare = true;
        multiRegionCapture->drainCapturedChunks(nullptr);
      }
    }
    anyFinalizedInPrepare = adoptedFinalized || finalizedInPrepare;
    anyTargetedInPrepare =
        (adoptedFinalized && adoptedTargeted) ||
        (finalizedInPrepare && finalizedTargeted);
    needDisarmUi = finalizedInPrepare;
    const bool wasArmed = isCaptureArmed();
    prevCapRate = multiRegionCapture->getSampleRate();
    const auto savedTargetRange =
        wasArmed ? multiRegionCapture->getArmedTargetRange() : std::nullopt;
    const int scratchChannels = juce::jlimit(
        2, 32,
        std::max(getMainBusNumInputChannels(), getMainBusNumOutputChannels()));
    const int scratchSamples = juce::jlimit(64, 1048576, samplesPerBlock);
    auto resizeScratch = [this, scratchChannels, scratchSamples]() {
      capturePlaybackScratch.setSize(scratchChannels, scratchSamples);
      capturePlaybackScratch.clear();
      dryMixScratch.setSize(scratchChannels, scratchSamples);
      dryMixScratch.clear();
    };
    bool drainedInPrepare = false;
    bool drainedInPrepareTargeted = false;
    if (multiRegionCapture->prepare(sampleRate, scratchChannels, scratchSamples,
                                    MAX_CAPTURE_SECONDS, 4.0, resizeScratch,
                                    &drainedInPrepare,
                                    &drainedInPrepareTargeted)) {
      preparedOk = true;
      if (drainedInPrepare) {
        anyFinalizedInPrepare = true;
        anyTargetedInPrepare =
            anyTargetedInPrepare || drainedInPrepareTargeted;
        needDisarmUi = true;
      }
      rateChanged = prevCapRate > 0.0 && sampleRate > 0.0 &&
                    !juce::approximatelyEqual(prevCapRate, sampleRate);
      if (wasArmed && !drainedInPrepare) {
        if (savedTargetRange.has_value()) {
          auto s0 = savedTargetRange->first;
          auto s1 = savedTargetRange->second;
          if (rateChanged) {
            const double ratio = sampleRate / prevCapRate;
            s0 = std::max<std::int64_t>(
                0, static_cast<std::int64_t>(
                       std::llround(static_cast<double>(s0) * ratio)));
            const auto maxTimeline =
                static_cast<std::int64_t>(std::llround(sampleRate * 3600.0 * 24.0));
            if (maxTimeline > 1 && s0 >= maxTimeline)
              s0 = maxTimeline - 1;
            s1 = std::max<std::int64_t>(
                s0 + 1, static_cast<std::int64_t>(
                            std::llround(static_cast<double>(s1) * ratio)));
            const auto maxSpan = multiRegionCapture->getMaxTotalCapturedSamples();
            if (maxSpan > 0 && s1 - s0 > maxSpan)
              s1 = s0 + maxSpan;
            if (maxTimeline > 0 && s1 > maxTimeline)
              s1 = maxTimeline;
          }
          multiRegionCapture->armCaptureRange(s0, s1);
        } else {
          multiRegionCapture->armCapture();
        }
      }
    }
  }
  if (needDisarmUi) {
    if (auto *mm = juce::MessageManager::getInstanceWithoutCreating();
        mm != nullptr && mm->isThisTheMessageThread()) {
      disarmCaptureUi();
    } else {
      pendingDisarmUi.store(true, std::memory_order_release);
      if (mm != nullptr)
        captureTakeLauncher.triggerAsyncUpdate();
    }
  }

  if (preparedOk) {
    if (std::isfinite(sampleRate) && sampleRate >= 8000.0 &&
        sampleRate <= 384000.0) {
      hostSampleRate.store(sampleRate, std::memory_order_relaxed);
    }
    realtimeProcessor.prepareToPlay(sampleRate, samplesPerBlock);
  }
  if (ipcBridge)
    ipcBridge->refreshDescriptorAsync();

  // Report zero latency — PitchNet uses pre-computed audio buffers,
  // so output at time T corresponds to input at time T (no analysis delay).
  setLatencySamples(0);

#if JucePlugin_Enable_ARA
  prepareToPlayForARA(sampleRate, samplesPerBlock,
                      getMainBusNumOutputChannels(), getProcessingPrecision());

  // Rebuild the headless playback buffer now that the host sample rate is known
  // and the ARA renderers exist. This makes UI-closed playback ready at the
  // correct rate (fixing the buzz that came from falling back to the raw ARA
  // source) regardless of whether state restore ran before or after this.
  if (isPlaybackRenderer())
    ensureHeadlessAraBinding();
#endif

  if (preparedOk && rateChanged) {
    const double ratio = sampleRate / prevCapRate;
    const juce::ScopedLock ql(captureQueueLock);
    for (auto &q : dirtyRegionQueue) {
      q.item.startSample = std::max<std::int64_t>(
          0, static_cast<std::int64_t>(
                 std::llround(static_cast<double>(q.item.startSample) * ratio)));
      q.item.endSample = std::max<std::int64_t>(
          q.item.startSample + 1,
          static_cast<std::int64_t>(
              std::llround(static_cast<double>(q.item.endSample) * ratio)));
      q.item.sampleRate = sampleRate;
    }
    if (activeDirtyItem.has_value()) {
      activeDirtyItem->startSample = std::max<std::int64_t>(
          0, static_cast<std::int64_t>(std::llround(
                 static_cast<double>(activeDirtyItem->startSample) * ratio)));
      activeDirtyItem->endSample = std::max<std::int64_t>(
          activeDirtyItem->startSample + 1,
          static_cast<std::int64_t>(std::llround(
              static_cast<double>(activeDirtyItem->endSample) * ratio)));
    }
  }
  if (anyFinalizedInPrepare ||
      (preparedOk && rateChanged && multiRegionCapture->getRegionCount() > 0)) {
    const bool useZeroMin = anyFinalizedInPrepare ? anyTargetedInPrepare : true;
    if (auto *mm = juce::MessageManager::getInstanceWithoutCreating();
        mm != nullptr && mm->isThisTheMessageThread()) {
      enqueueDirtyCaptureRegions(useZeroMin ? 0.0 : 0.5);
      pumpDirtyCaptureRegionQueue();
    } else {
      dispatchFinalizedCapture(useZeroMin);
    }
  }
  lastCaptureUiState.store(multiRegionCapture->getState(),
                           std::memory_order_release);
  triggerAsyncUpdate();

  // Preparing the processor is a lifecycle operation, so this is the safe
  // place to rebuild a UI-closed playback buffer for the current host rate.
  // Never defer this to processBlock(): setProject() copies/resamples the
  // complete project waveform and takes a lock.
#if JucePlugin_Enable_ARA
  // ARA playback renderers were already handled by ensureHeadlessAraBinding()
  // above; this branch is for an ordinary/non-ARA instance of the same binary.
  if (!isPlaybackRenderer() && !hasEditorOpenAtomic())
    bindRealtimeProcessorHeadless();
#else
  if (!hasEditorOpenAtomic())
    bindRealtimeProcessorHeadless();
#endif

  // Non-ARA offline rendering may start immediately after preparation. The
  // cache worker only resamples a private waveform snapshot and never waits
  // for host/message-thread work, so it is safe to finish here, not in DSP.
#if JucePlugin_Enable_ARA
  if (!isPlaybackRenderer())
#endif
    realtimeProcessor.waitForPendingUpdate();
}

void PitchNetAudioProcessor::releaseResources() {
  CAPTURE_DIAG("releaseResources this=" + CAPTURE_DIAG_ID(this) +
               " state=" + captureDiagStateName(multiRegionCapture->getState()) +
               " regions=" +
               juce::String(static_cast<int>(multiRegionCapture->getRegionCount())));
  // Adobe Audition deactivates the plug-in when the transport stops and never
  // delivers a stopped block, so the take must be finished here.
  bool adoptedTargeted = false;
  if (adoptFinalizedCaptureTake(&adoptedTargeted)) {
    if (auto *mm = juce::MessageManager::getInstanceWithoutCreating();
        mm != nullptr && mm->isThisTheMessageThread()) {
      enqueueDirtyCaptureRegions(adoptedTargeted ? 0.0 : 0.5);
      pumpDirtyCaptureRegionQueue();
    } else {
      dispatchFinalizedCapture(adoptedTargeted);
    }
  }
  finalizeCaptureForHostStop();
#if JucePlugin_Enable_ARA
  releaseResourcesForARA();
#endif
}

// ============================================================================
// Bus Layout
// ============================================================================

#if !JucePlugin_PreferredChannelConfigurations
bool PitchNetAudioProcessor::isBusesLayoutSupported(
    const BusesLayout &layouts) const {
  if (layouts.getMainOutputChannelSet() != layouts.getMainInputChannelSet())
    return false;
  auto out = layouts.getMainOutputChannelSet();
  return out == juce::AudioChannelSet::mono() ||
         out == juce::AudioChannelSet::stereo();
}
#endif

// ============================================================================
// Mode Detection
// ============================================================================

bool PitchNetAudioProcessor::isARAModeActive() const {
#if JucePlugin_Enable_ARA
  if (auto *editor = getActiveEditor()) {
    if (auto *araEditor =
            dynamic_cast<juce::AudioProcessorEditorARAExtension *>(editor)) {
      if (auto *editorView = araEditor->getARAEditorView()) {
        return editorView->getDocumentController() != nullptr;
      }
    }
  }
#endif
  return false;
}

HostCompatibility::HostInfo PitchNetAudioProcessor::getHostInfo() const {
  return HostCompatibility::detectHost(
      const_cast<PitchNetAudioProcessor *>(this));
}

juce::String PitchNetAudioProcessor::getHostStatusMessage() const {
  auto hostInfo = getHostInfo();
  bool araActive = isARAModeActive();

  if (hostInfo.type != HostCompatibility::HostType::Unknown) {
    if (araActive)
      return hostInfo.name + " - ARA Mode";
    if (hostInfo.supportsARA)
      return hostInfo.name + " - Non-ARA (ARA Available)";
    return hostInfo.name + " - Non-ARA Mode";
  }
  return araActive ? "ARA Mode" : "Non-ARA Mode";
}

// ============================================================================
// Output Processing (Bypass, Dry/Wet, Gain)
// ============================================================================

void PitchNetAudioProcessor::applyOutputProcessing(
    juce::AudioBuffer<float> &processedBuffer,
    const juce::AudioBuffer<float> &dryBuffer) {
  const int numSamples = processedBuffer.getNumSamples();
  const int numChannels = processedBuffer.getNumChannels();

  // Read parameters (lock-free atomic loads)
  const float dryWetPercent = dryWetParamValue->load();
  const float outputGainDb = outputGainParamValue->load();

  // Apply dry/wet mix
  const float wetAmount = dryWetPercent / 100.0f;
  if (wetAmount < 1.0f) {
    const float dryAmount = 1.0f - wetAmount;
    const int dryChannels =
        std::min(numChannels, dryBuffer.getNumChannels());
    const int drySamples =
        std::min(numSamples, dryBuffer.getNumSamples());

    for (int ch = 0; ch < dryChannels; ++ch) {
      // processed = dry * dryAmount + wet * wetAmount
      const float *dryData = dryBuffer.getReadPointer(ch);
      float *wetData = processedBuffer.getWritePointer(ch);
      for (int i = 0; i < drySamples; ++i)
        wetData[i] = dryData[i] * dryAmount + wetData[i] * wetAmount;
    }
  }

  // Apply output gain
  if (std::abs(outputGainDb) > 0.01f) {
    const float gainLinear = std::pow(10.0f, outputGainDb / 20.0f);
    processedBuffer.applyGain(gainLinear);
  }
}

// ============================================================================
// Parameter Change Detection (Audio Thread -> Message Thread)
// ============================================================================

void PitchNetAudioProcessor::checkParameterChanges() {
  if (!hasEditorOpenAtomic())
    return;

  const float pitchOffset = pitchOffsetParamValue->load();
  const float formantShift = formantShiftParamValue->load();

  const bool pitchChanged = std::abs(pitchOffset - cachedPitchOffset) > 0.001f;
  const bool formantChanged =
      std::abs(formantShift - cachedFormantShift) > 0.001f;

  if (!pitchChanged && !formantChanged)
    return;

  cachedPitchOffset = pitchOffset;
  cachedFormantShift = formantShift;

  // Store latest values and dispatch to message thread (coalesced)
  auto syncState = paramSyncState;
  syncState->pitchOffset.store(pitchOffset, std::memory_order_release);
  syncState->formantShift.store(formantShift, std::memory_order_release);
  syncState->needsResynth.store(true, std::memory_order_release);

  if (!syncState->pending.exchange(true, std::memory_order_acq_rel))
    paramSyncUpdater.triggerAsyncUpdate();
}

// ============================================================================
// Process Block
// ============================================================================

void PitchNetAudioProcessor::processBlock(juce::AudioBuffer<float> &buffer,
                                           juce::MidiBuffer &midiMessages) {
  juce::ignoreUnused(midiMessages);
  juce::ScopedNoDenormals noDenormals;
  bool didProcessHostSync = false;

  // Check bypass — if bypassed, pass through input unchanged
  const bool bypassed = bypassParamValue->load() >= 0.5f;
#if PITCHNET_CAPTURE_DIAGNOSTICS
  if (bypassed != captureDiagLastBypassed)
    CAPTURE_DIAG(juce::String("bypass param ") + (bypassed ? "ON" : "OFF") +
                 " state=" + captureDiagStateName(multiRegionCapture->getState()));
  captureDiagLastBypassed = bypassed;
#endif
  if (bypassed) {
    // Transport sync still needs to run even when bypassed
    transportController.processBlock(getPlayHead(), getHostSampleRate());
    return; // Input buffer passes through unchanged
  }

#if JucePlugin_Enable_ARA
  // ARA mode: let ARA renderer handle audio, then apply output processing.
  // Do not call isARAModeActive() here; it queries the editor and must only run
  // on the message thread.
  {
    transportController.processBlock(getPlayHead(), getHostSampleRate());
    didProcessHostSync = true;
    checkParameterChanges();

    const bool useNonAraMultiRegionOnBus =
        !isPlaybackRenderer() &&
        (isCaptureArmed() ||
         (multiRegionCapture && multiRegionCapture->hasPlaybackSnapshot()));

    if (!useNonAraMultiRegionOnBus &&
        processBlockForARA(buffer, isRealtime(), getPlayHead())) {
      // ARA playback has no meaningful input/dry buffer. The playback renderer
      // replaces the buffer from ARA audio modifications or original sources,
      // so mixing against the host input can mute playback when that input is
      // silent. Keep only the final output gain here.
      const float outputGainDb = outputGainParamValue->load();
      if (std::abs(outputGainDb) > 0.01f)
        buffer.applyGain(std::pow(10.0f, outputGainDb / 20.0f));
      sanitiseARAOutput(buffer);
      return;
    }
  }
#endif

  // Process transport control requests and update sync state. ARA reaches this
  // point only when the ARA path did not handle the block.
  if (!didProcessHostSync)
    transportController.processBlock(getPlayHead(), getHostSampleRate());

  // Check for parameter automation changes (pitch offset, formant shift)
  checkParameterChanges();

  // Non-ARA mode
  juce::AudioPlayHead::PositionInfo posInfo;
  if (auto *playHead = getPlayHead()) {
    if (auto info = playHead->getPosition())
      posInfo = *info;
    else {
#if PITCHNET_CAPTURE_DIAGNOSTICS
      if (captureDiagLastHadPosition)
        CAPTURE_DIAG("processBlock: playhead returned no position - block "
                     "skipped, state=" +
                     juce::String(captureDiagStateName(
                         multiRegionCapture->getState())));
      captureDiagLastHadPosition = false;
#endif
      return; // Unknown transport is not evidence that recording stopped.
    }
  } else {
#if PITCHNET_CAPTURE_DIAGNOSTICS
    if (captureDiagLastHadPosition)
      CAPTURE_DIAG("processBlock: no playhead - block skipped");
    captureDiagLastHadPosition = false;
#endif
    return;
  }
#if PITCHNET_CAPTURE_DIAGNOSTICS
  if (!captureDiagLastHadPosition)
    CAPTURE_DIAG("processBlock: playhead position available again");
  captureDiagLastHadPosition = true;
#endif

  processNonARAMode(buffer, posInfo,
                    isRealtime() == juce::AudioProcessor::Realtime::yes);
}

void PitchNetAudioProcessor::processBlockBypassed(
    juce::AudioBuffer<float> &buffer, juce::MidiBuffer &midiMessages) {
  juce::ignoreUnused(midiMessages);
#if PITCHNET_CAPTURE_DIAGNOSTICS
  if (!captureDiagLastBypassed)
    CAPTURE_DIAG("processBlockBypassed (host bypass) state=" +
                 juce::String(captureDiagStateName(
                     multiRegionCapture->getState())));
  captureDiagLastBypassed = true;
#endif

  // Transport sync still runs when bypassed so cursor stays in sync
  transportController.processBlock(getPlayHead(), getHostSampleRate());

  // Input passes through unchanged (buffer already contains input)
}

void PitchNetAudioProcessor::processNonARAMode(
    juce::AudioBuffer<float> &buffer,
    const juce::AudioPlayHead::PositionInfo &posInfo, bool isRealtime) {
  const int numSamples = buffer.getNumSamples();
  const int numChannels = buffer.getNumChannels();
  const bool hostIsPlaying = posInfo.getIsPlaying();

  // Check if we have analyzed project ready for real-time processing. In
  // non-ARA hosts, state can be restored before the editor is opened, so the
  // processor-owned snapshot must be enough for playback.
  bool hasProject =
      atomicHasAnalyzedProject.load(std::memory_order_acquire) ||
      (araAnalysisReady.load(std::memory_order_acquire) &&
       atomicHasCachedProject.load(std::memory_order_acquire)) ||
      realtimeProcessor.isReady();

#if PITCHNET_CAPTURE_DIAGNOSTICS
  {
    const auto diagState = multiRegionCapture->getState();
    const int signature = (hostIsPlaying ? 1 : 0) | (isRealtime ? 2 : 0) |
                          (hasProject ? 4 : 0) |
                          (hasEditorOpenAtomic() ? 8 : 0) |
                          (static_cast<int>(diagState) << 4);
    if (signature != captureDiagLastSignature) {
      captureDiagLastSignature = signature;
      const auto pos = posInfo.getTimeInSamples();
      CAPTURE_DIAG("block: playing=" + juce::String((int)hostIsPlaying) +
                   " realtime=" + juce::String((int)isRealtime) +
                   " state=" + captureDiagStateName(diagState) +
                   " armed=" + juce::String((int)isCaptureArmed()) +
                   " hasProject=" + juce::String((int)hasProject) +
                   " editor=" + juce::String((int)hasEditorOpenAtomic()) +
                   " pos=" + (pos ? juce::String(*pos) : juce::String("none")) +
                   " n=" + juce::String(numSamples) +
                   " regions=" +
                   juce::String(static_cast<int>(multiRegionCapture->getRegionCountAtomic())));
    }
    if (diagState == pitchnet::capture::CaptureState::Capturing &&
        getHostSampleRate() > 0.0) {
      const int bucket = static_cast<int>(
          multiRegionCapture->getTotalCapturedSamplesAtomic() / getHostSampleRate() / 10.0);
      if (bucket != captureDiagLastSecondsBucket) {
        captureDiagLastSecondsBucket = bucket;
        CAPTURE_DIAG("capturing: " + juce::String(bucket * 10) +
                     "s captured, realtime=" + juce::String((int)isRealtime));
      }
    } else {
      captureDiagLastSecondsBucket = -1;
    }
  }
#endif

  // Update UI cursor position from host playback position (only when we have
  // analyzed audio)
  if (isRealtime && hasEditorOpenAtomic() && hasProject) {
    auto state = hostUiSyncState;
    if (hostIsPlaying) {
      double timeInSeconds = 0.0;
      if (auto samples = posInfo.getTimeInSamples())
        timeInSeconds = static_cast<double>(*samples) / getHostSampleRate();
      else if (auto time = posInfo.getTimeInSeconds())
        timeInSeconds = *time;

      state->latestSeconds.store(timeInSeconds, std::memory_order_release);
      if (!state->posPending.exchange(true, std::memory_order_acq_rel))
        hostUiSyncUpdater.triggerAsyncUpdate();
    } else {
      if (!state->stoppedPending.exchange(true, std::memory_order_acq_rel))
        hostUiSyncUpdater.triggerAsyncUpdate();
    }
  }

  if (!hostIsPlaying) {
    // Still let the capture state machine observe transport stop so it can
    // finalize and dispatch analysis, but never output audio when stopped.
    const bool captureWasRunning =
        multiRegionCapture->getState() ==
        pitchnet::capture::CaptureState::Capturing;
    multiRegionCapture->processCaptureBlock(buffer, false);

    if (const auto finGen = multiRegionCapture->getFinalizeRequestGeneration();
        finGen != 0) {
      bool targeted = false;
      if (multiRegionCapture->finalizeCapture(&targeted, finGen)) {
        lastCaptureUiState.store(multiRegionCapture->getState(),
                                 std::memory_order_release);
        pendingDisarmUi.store(true, std::memory_order_release);
      }
    }

    if (captureWasRunning &&
        multiRegionCapture->getState() !=
            pitchnet::capture::CaptureState::Capturing) {
      lastCaptureUiState.store(multiRegionCapture->getState(),
                               std::memory_order_release);
      pendingDisarmUi.store(true, std::memory_order_release);
    }

    // Audition the synthesized edit for the selected range while stopped.
    // Only fires when a project is analyzed and ready, so it never interferes
    // with capture finalization above.
    if (processPluginPreview(buffer))
      return;

    buffer.clear();
    return;
  }

  const bool hasSparsePlayback =
      multiRegionCapture && multiRegionCapture->hasPlaybackSnapshot();
  if (!isCaptureArmed() && (hasProject || hasSparsePlayback)) {
    // Note assignment mode: the take as recorded, which is the input.
    if (nonAraOriginalPlayback.load())
      return;

    if (hasSparsePlayback) {
      const float outputGainDb = outputGainParamValue->load();
      const bool applyGain = std::abs(outputGainDb) > 0.01f;
      const float outputGainLin =
          applyGain ? std::pow(10.0f, outputGainDb / 20.0f) : 1.0f;
      if (capturePlaybackScratch.getNumChannels() >= numChannels &&
          capturePlaybackScratch.getNumSamples() > 0) {
        const float dryWet = dryWetParamValue->load();
        const bool needDry = dryWet < 99.9f &&
                             dryMixScratch.getNumChannels() >= numChannels &&
                             dryMixScratch.getNumSamples() > 0;
        const int maxChunk =
            needDry ? std::min(capturePlaybackScratch.getNumSamples(),
                               dryMixScratch.getNumSamples())
                    : capturePlaybackScratch.getNumSamples();
        const double capRate = multiRegionCapture->getSampleRate();
        const double effectiveRate = capRate > 0.0 ? capRate : getHostSampleRate();

        for (int offset = 0; offset < numSamples; offset += maxChunk) {
          const int chunkLen = std::min(maxChunk, numSamples - offset);
          juce::AudioBuffer<float> inChunk(buffer.getArrayOfWritePointers(),
                                           numChannels, offset, chunkLen);
          juce::AudioBuffer<float> outView(
              capturePlaybackScratch.getArrayOfWritePointers(), numChannels,
              chunkLen);
          auto chunkPosInfo = posInfo;
          if (auto s = posInfo.getTimeInSamples()) {
            if (*s > std::numeric_limits<juce::int64>::max() - offset) {
              if (applyGain) {
                juce::AudioBuffer<float> tail(buffer.getArrayOfWritePointers(),
                                              numChannels, offset,
                                              numSamples - offset);
                tail.applyGain(outputGainLin);
              }
              break;
            }
            chunkPosInfo.setTimeInSamples(*s + offset);
          }
          if (auto sec = posInfo.getTimeInSeconds(); sec && effectiveRate > 0.0)
            chunkPosInfo.setTimeInSeconds(
                *sec + static_cast<double>(offset) / effectiveRate);

          if (needDry) {
            for (int ch = 0; ch < numChannels; ++ch)
              dryMixScratch.copyFrom(ch, 0, inChunk, ch, 0, chunkLen);
          }

          if (multiRegionCapture->processPlaybackBlock(inChunk, outView,
                                                       &chunkPosInfo)) {
            for (int ch = 0; ch < numChannels; ++ch)
              inChunk.copyFrom(ch, 0, outView, ch, 0, chunkLen);
            if (needDry) {
              juce::AudioBuffer<float> dryView(
                  dryMixScratch.getArrayOfWritePointers(), numChannels, chunkLen);
              applyOutputProcessing(inChunk, dryView);
            } else if (applyGain) {
              inChunk.applyGain(outputGainLin);
            }
          } else if (applyGain) {
            // Apply outputGainDb uniformly to gaps so there is no level step at region edges.
            inChunk.applyGain(outputGainLin);
          }
        }
      } else if (applyGain) {
        // Stay allocation-free if scratch buffers are undersized; never fall through to realtimeProcessor.
        buffer.applyGain(outputGainLin);
      }
      return;
    }

    if (!realtimeProcessor.isReady())
      return;

    const float outputGainDb = outputGainParamValue->load();
    const bool applyGain = std::abs(outputGainDb) > 0.01f;
    const float outputGainLin =
        applyGain ? std::pow(10.0f, outputGainDb / 20.0f) : 1.0f;
    if (capturePlaybackScratch.getNumChannels() >= numChannels &&
        capturePlaybackScratch.getNumSamples() > 0) {
      const float dryWet = dryWetParamValue->load();
      const bool needDry = dryWet < 99.9f &&
                           dryMixScratch.getNumChannels() >= numChannels &&
                           dryMixScratch.getNumSamples() > 0;
      const int maxChunk =
          needDry ? std::min(capturePlaybackScratch.getNumSamples(),
                             dryMixScratch.getNumSamples())
                  : capturePlaybackScratch.getNumSamples();
      const double effectiveRate = getHostSampleRate();

      for (int offset = 0; offset < numSamples; offset += maxChunk) {
        const int chunkLen = std::min(maxChunk, numSamples - offset);
        juce::AudioBuffer<float> inChunk(buffer.getArrayOfWritePointers(),
                                         numChannels, offset, chunkLen);
        juce::AudioBuffer<float> outView(
            capturePlaybackScratch.getArrayOfWritePointers(), numChannels,
            chunkLen);
        auto chunkPosInfo = posInfo;
        if (auto s = posInfo.getTimeInSamples()) {
          if (*s > std::numeric_limits<juce::int64>::max() - offset)
            break;
          chunkPosInfo.setTimeInSamples(*s + offset);
        }
        if (auto sec = posInfo.getTimeInSeconds(); sec && effectiveRate > 0.0)
          chunkPosInfo.setTimeInSeconds(
              *sec + static_cast<double>(offset) / effectiveRate);
        if (needDry) {
          for (int ch = 0; ch < numChannels; ++ch)
            dryMixScratch.copyFrom(ch, 0, inChunk, ch, 0, chunkLen);
        }
        if (realtimeProcessor.processBlock(inChunk, outView, &chunkPosInfo)) {
          for (int ch = 0; ch < numChannels; ++ch)
            inChunk.copyFrom(ch, 0, outView, ch, 0, chunkLen);
          if (needDry) {
            juce::AudioBuffer<float> dryView(
                dryMixScratch.getArrayOfWritePointers(), numChannels, chunkLen);
            applyOutputProcessing(inChunk, dryView);
          } else if (applyGain) {
            inChunk.applyGain(outputGainLin);
          }
        }
      }
    } else if (applyGain) {
      buffer.applyGain(outputGainLin);
    }
    return;
  }

  // Capture mode (lock-free, allocation-free audio-thread handoff)
  const double capRate = multiRegionCapture->getSampleRate();
  const double effectiveRate = capRate > 0.0 ? capRate : getHostSampleRate();
  const auto stateBeforeCapture = multiRegionCapture->getState();
  if (stateBeforeCapture == pitchnet::capture::CaptureState::WaitingForAudio &&
      !multiRegionCapture->isTargetedRangeActive()) {
    double offsetSec = 0.0;
    if (auto samples = posInfo.getTimeInSamples())
      offsetSec = effectiveRate > 0.0
                      ? std::max(0.0, static_cast<double>(*samples) / effectiveRate)
                      : 0.0;
    else if (auto seconds = posInfo.getTimeInSeconds())
      offsetSec = std::max(0.0, *seconds);
    liveCaptureUiState->timelineOffsetSeconds.store(offsetSec);
  }

  std::optional<std::int64_t> captureHostPosition;
  if (auto samples = posInfo.getTimeInSamples())
    captureHostPosition = static_cast<std::int64_t>(*samples);
  else if (auto seconds = posInfo.getTimeInSeconds()) {
    const double prod = *seconds * effectiveRate;
    if (std::isfinite(prod) && prod >= -9007199254740992.0 &&
        prod <= 9007199254740992.0) {
      captureHostPosition = static_cast<std::int64_t>(std::llround(prod));
    }
  }

  multiRegionCapture->processCaptureBlock(buffer, hostIsPlaying,
                                          captureHostPosition);

  // UI: transition into recording (lock-free; drained on message thread)
  auto currentState = multiRegionCapture->getState();
  if (currentState != lastCaptureUiState.load(std::memory_order_acquire)) {
    if (currentState == pitchnet::capture::CaptureState::Capturing)
      pendingRecordingUiStatus.store(true, std::memory_order_release);
    lastCaptureUiState.store(currentState, std::memory_order_release);
  }

  if (const auto finGen = multiRegionCapture->getFinalizeRequestGeneration();
      finGen != 0) {
    bool targeted = false;
    if (multiRegionCapture->finalizeCapture(&targeted, finGen)) {
      lastCaptureUiState.store(multiRegionCapture->getState(),
                               std::memory_order_release);
      pendingDisarmUi.store(true, std::memory_order_release);
    }
  }

  // Passthrough during capture
}

// ============================================================================
// Non-ARA Capture Control
// ============================================================================

void PitchNetAudioProcessor::handleAsyncUpdate() {
  if (wrapperType == wrapperType_AudioUnit)
    updateHostDisplay(juce::AudioProcessorListener::ChangeDetails{}
                          .withTailLengthChanged(true));
}

void PitchNetAudioProcessor::setCaptureDrainTimerRunning(bool shouldRun) {
  auto *mm = juce::MessageManager::getInstanceWithoutCreating();
  if (mm == nullptr)
    return;
  if (mm->isThisTheMessageThread()) {
    if (shouldRun)
      captureDrainTimer.startTimer(30);
    else if (!shouldKeepCaptureDrainTimerRunning())
      captureDrainTimer.stopTimer();
    return;
  }
  juce::MessageManager::callAsync([gate = lifetimeGate, shouldRun]() {
    if (!gate || !gate->alive.load(std::memory_order_acquire))
      return;
    std::lock_guard<std::mutex> execLock(gate->execMutex);
    if (!gate->alive.load(std::memory_order_acquire) || gate->owner == nullptr)
      return;
    auto *owner = gate->owner;
    if (shouldRun) {
      if (owner->shouldKeepCaptureDrainTimerRunning()) {
        owner->captureDrainTimer.startTimer(30);
      }
    } else if (!owner->shouldKeepCaptureDrainTimerRunning()) {
      owner->captureDrainTimer.stopTimer();
    }
  });
}

bool PitchNetAudioProcessor::shouldKeepCaptureDrainTimerRunning() const {
  if (isCaptureArmed() || hasQueuedDirtyRegions() ||
      pendingFinalizeMask.load(std::memory_order_acquire) != 0u ||
      pendingDisarmUi.load(std::memory_order_acquire) ||
      pendingRecordingUiStatus.load(std::memory_order_acquire) ||
      finalizeCaptureOnMessageThread.load(std::memory_order_acquire)) {
    return true;
  }
  return multiRegionCapture &&
         (multiRegionCapture->hasRetiredSnapshots() ||
          multiRegionCapture->getState() ==
              pitchnet::capture::CaptureState::Complete);
}

bool PitchNetAudioProcessor::hasQueuedDirtyRegions() const {
  const juce::ScopedLock ql(captureQueueLock);
  return !dirtyRegionQueue.empty() || dirtyRegionAnalysisActive;
}

void PitchNetAudioProcessor::startCapture() {
  bool drainedFinalized = false;
  bool drainedTargeted = false;
  {
    const juce::ScopedLock cl(captureControlLock);
    auto state = liveCaptureUiState;
    state->generation.fetch_add(1);
    state->pending.store(false);
    state->latestSamples.store(0);
    state->sentSamples.store(0);
    state->timelineOffsetSeconds.store(0.0);
    pendingDisarmUi.store(false, std::memory_order_release);
    pendingRecordingUiStatus.store(false, std::memory_order_release);
    multiRegionCapture->armCapture(&drainedFinalized, &drainedTargeted);
    lastCaptureUiState.store(multiRegionCapture->getState(),
                             std::memory_order_release);
    setCaptureDrainTimerRunning(true);
  }
  if (drainedFinalized) {
    if (auto *mm = juce::MessageManager::getInstanceWithoutCreating();
        mm != nullptr && mm->isThisTheMessageThread()) {
      enqueueDirtyCaptureRegions(drainedTargeted ? 0.0 : 0.5);
      pumpDirtyCaptureRegionQueue();
    } else {
      dispatchFinalizedCapture(drainedTargeted);
    }
  }
  CAPTURE_DIAG("startCapture (armed) this=" + CAPTURE_DIAG_ID(this));
  if (auto *mm = juce::MessageManager::getInstanceWithoutCreating();
      mm != nullptr && mm->isThisTheMessageThread())
    handleAsyncUpdate();
  else
    triggerAsyncUpdate();
}

bool PitchNetAudioProcessor::startCaptureRange(std::int64_t startSample,
                                               std::int64_t endSample) {
  bool drainedFinalized = false;
  bool drainedTargeted = false;
  bool armed = false;
  {
    const juce::ScopedLock cl(captureControlLock);
    armed = multiRegionCapture->armCaptureRange(startSample, endSample,
                                                &drainedFinalized,
                                                &drainedTargeted);
    if (armed) {
      auto state = liveCaptureUiState;
      state->generation.fetch_add(1);
      state->pending.store(false);
      state->latestSamples.store(0);
      state->sentSamples.store(0);
      const double sr = multiRegionCapture->getSampleRate();
      const double startSec = sr > 0.0 ? static_cast<double>(startSample) / sr : 0.0;
      state->timelineOffsetSeconds.store(startSec);
      pendingDisarmUi.store(false, std::memory_order_release);
      pendingRecordingUiStatus.store(false, std::memory_order_release);
      lastCaptureUiState.store(multiRegionCapture->getState(),
                               std::memory_order_release);
      setCaptureDrainTimerRunning(true);
    }
  }
  if (drainedFinalized) {
    if (auto *mm = juce::MessageManager::getInstanceWithoutCreating();
        mm != nullptr && mm->isThisTheMessageThread()) {
      enqueueDirtyCaptureRegions(drainedTargeted ? 0.0 : 0.5);
      pumpDirtyCaptureRegionQueue();
    } else {
      dispatchFinalizedCapture(drainedTargeted);
    }
  }
  if (!armed)
    return false;
  CAPTURE_DIAG("startCaptureRange (armed) start=" + juce::String(startSample) +
               " end=" + juce::String(endSample));
  if (auto *mm = juce::MessageManager::getInstanceWithoutCreating();
      mm != nullptr && mm->isThisTheMessageThread())
    handleAsyncUpdate();
  else
    triggerAsyncUpdate();
  return true;
}

void PitchNetAudioProcessor::stopCaptureLocked() {
  CAPTURE_DIAG("stopCapture (disarmed by user) state=" +
               juce::String(captureDiagStateName(multiRegionCapture->getState())) +
               " regions=" +
               juce::String(static_cast<int>(multiRegionCapture->getRegionCount())));
  multiRegionCapture->stopCapture();
  pendingFinalizeMask.store(0u, std::memory_order_release);
  pendingDisarmUi.store(false, std::memory_order_release);
  pendingRecordingUiStatus.store(false, std::memory_order_release);
  finalizeCaptureOnMessageThread.store(false, std::memory_order_release);
  lastCaptureUiState.store(multiRegionCapture->getState(),
                           std::memory_order_release);
}

void PitchNetAudioProcessor::stopCapture() {
  {
    const juce::ScopedLock cl(captureControlLock);
    stopCaptureLocked();
  }
  if (!shouldKeepCaptureDrainTimerRunning()) {
    setCaptureDrainTimerRunning(false);
  }
  if (auto *mm = juce::MessageManager::getInstanceWithoutCreating();
      mm != nullptr && mm->isThisTheMessageThread())
    handleAsyncUpdate();
  else
    triggerAsyncUpdate();
}

void PitchNetAudioProcessor::refreshAtomicHasCachedProject() noexcept {
  bool hasAny = (araAnalysisProjectSnapshot != nullptr);
  bool hasHydrated = false;
  bool hasAnalyzed = false;
  if (auto *mm = juce::MessageManager::getInstanceWithoutCreating();
      mm != nullptr && mm->isThisTheMessageThread() &&
      mainComponent != nullptr && mainComponent->hasAnalyzedProject()) {
    hasAnalyzed = true;
  }
  if (araAnalysisProjectSnapshot != nullptr) {
    const auto &audio = araAnalysisProjectSnapshot->getAudioData();
    hasAnalyzed =
        hasAnalyzed ||
        (audio.waveform.getNumSamples() > 0 &&
         (!audio.f0.empty() || araAnalysisProjectSnapshot->isPolyphonic()));
    hasHydrated =
        (araAnalysisProjectSnapshot->isPolyphonic() ||
         araAnalysisProjectSnapshot->getPendingPolyphonicRestore() != nullptr)
            ? (araAnalysisProjectSnapshot->getPolyphonicTake() != nullptr &&
               audio.waveform.getNumSamples() > 0 &&
               audio.originalWaveform.getNumSamples() > 0)
            : (audio.getNumFrames() > 0 &&
               audio.waveform.getNumSamples() > 0 &&
               audio.originalWaveform.getNumSamples() > 0);
  }
#if JucePlugin_Enable_ARA
  if (!hasAny)
    hasAny = hasAnyAraRegionProject();
  if (!hasHydrated) {
    for (const auto &entry : araRegions) {
      if (entry.second.project == nullptr)
        continue;
      if (araRegionProjectNeedsSourceHydration(entry.first))
        continue;
      const auto &audio = entry.second.project->getAudioData();
      const bool entryHydrated =
          (entry.second.project->isPolyphonic() ||
           entry.second.project->getPendingPolyphonicRestore() != nullptr)
              ? (entry.second.project->getPolyphonicTake() != nullptr &&
                 audio.waveform.getNumSamples() > 0 &&
                 audio.originalWaveform.getNumSamples() > 0)
              : (audio.getNumFrames() > 0 &&
                 audio.waveform.getNumSamples() > 0 &&
                 audio.originalWaveform.getNumSamples() > 0);
      if (entryHydrated) {
        hasHydrated = true;
        break;
      }
    }
  }
#endif
  atomicHasCachedProject.store(hasAny, std::memory_order_relaxed);
  atomicHasHydratedProject.store(hasHydrated, std::memory_order_relaxed);
  atomicHasAnalyzedProject.store(hasAnalyzed, std::memory_order_release);
}

void PitchNetAudioProcessor::updateHeadlessAudioSnapshot(
    const Project *project) {
  std::shared_ptr<const HeadlessAudioSnapshot> next;
  if (project != nullptr) {
    const auto &buf = project->getPlaybackBuffer();
    if (buf.getNumSamples() > 0 && buf.getNumChannels() > 0) {
      auto copy = std::make_shared<HeadlessAudioSnapshot>();
      copy->waveform.makeCopyOf(buf);
      copy->sampleRate = project->getAudioData().sampleRate;
      next = std::move(copy);
    }
  }
  {
    const juce::ScopedLock lock(headlessAudioSnapshotLock);
    headlessAudioSnapshot = std::move(next);
  }
  refreshAtomicHasCachedProject();
}

void PitchNetAudioProcessor::bindRealtimeProcessorHeadless() {
  if (hasEditorOpenAtomic())
    return; // an open editor drives the binding
  std::shared_ptr<const HeadlessAudioSnapshot> snapshot;
  {
    const juce::ScopedLock lock(headlessAudioSnapshotLock);
    snapshot = headlessAudioSnapshot;
  }
  if (!snapshot) {
    realtimeProcessor.setProject(nullptr);
    return; // nothing analyzed yet
  }
  realtimeProcessor.setAudioSnapshot(snapshot->waveform, snapshot->sampleRate);
}

void PitchNetAudioProcessor::startPluginPreview(double startSeconds,
                                                double endSeconds) {
  pluginPreview.startSeconds.store(std::max(0.0, startSeconds));
  pluginPreview.endSeconds.store(std::max(0.0, endSeconds));
  pluginPreview.restart.store(true);
  pluginPreview.active.store(true);
}

void PitchNetAudioProcessor::stopPluginPreview() {
  pluginPreview.active.store(false);
}

void PitchNetAudioProcessor::startPluginAudition(
    const juce::AudioBuffer<float> &buffer, double sampleRate, bool loop) {
  if (buffer.getNumSamples() <= 0)
    return;

  // Drag and piano-key audition buffers are produced at the Project's sample
  // rate, which is not necessarily the current host rate (for example after a
  // session-rate change or when restoring captured state). The audio-thread
  // loop below deliberately uses integer cursors, so publish host-rate audio
  // here rather than letting one source sample incorrectly equal one host
  // sample.
  const double sourceRate =
      std::isfinite(sampleRate) && sampleRate > 0.0 ? sampleRate : 44100.0;
  const double srNow = getHostSampleRate();
  const double targetRate =
      std::isfinite(srNow) && srNow > 0.0
          ? srNow
          : sourceRate;
  auto preview = std::make_shared<juce::AudioBuffer<float>>();

  if (juce::approximatelyEqual(sourceRate, targetRate)) {
    preview->makeCopyOf(buffer);
  } else {
    const int sourceSamples = buffer.getNumSamples();
    const auto scaledLength = static_cast<juce::int64>(std::llround(
        static_cast<double>(sourceSamples) * targetRate / sourceRate));
    const int outputSamples = static_cast<int>(juce::jlimit<juce::int64>(
        1, std::numeric_limits<int>::max(), scaledLength));
    preview->setSize(buffer.getNumChannels(), outputSamples);

    const double sourceStep = sourceRate / targetRate;
    for (int channel = 0; channel < buffer.getNumChannels(); ++channel) {
      const auto *source = buffer.getReadPointer(channel);
      auto *output = preview->getWritePointer(channel);
      for (int sample = 0; sample < outputSamples; ++sample) {
        const double sourcePosition = std::min(
            static_cast<double>(sourceSamples - 1), sample * sourceStep);
        const int left = static_cast<int>(sourcePosition);
        const int right = std::min(sourceSamples - 1, left + 1);
        const float fraction = static_cast<float>(sourcePosition - left);
        output[sample] =
            source[left] + fraction * (source[right] - source[left]);
      }
    }
  }

  pluginAuditionLoopRequested.store(loop);
  std::atomic_store(&pluginAuditionBuffer, std::move(preview));
  pluginPreview.restart.store(true);
  pluginPreview.active.store(true);
}

void PitchNetAudioProcessor::stopPluginAudition() {
  std::atomic_store(&pluginAuditionBuffer,
                    std::shared_ptr<juce::AudioBuffer<float>>{});
  stopPluginPreview();
}

bool PitchNetAudioProcessor::processPluginPreview(
    juce::AudioBuffer<float> &buffer) {
  if (!pluginPreview.active.load())
    return false;

  const int numSamples = buffer.getNumSamples();
  const int numChannels = buffer.getNumChannels();

  // A fresh preview request restarts playback from the start of the range.
  if (pluginPreview.restart.exchange(false))
    pluginPreviewCursor = 0;

  if (auto audition = std::atomic_load(&pluginAuditionBuffer)) {
    buffer.clear();
    if (audition != activePluginAuditionBuffer) {
      previousPluginAuditionBuffer = activePluginAuditionBuffer;
      previousPluginAuditionCursor = pluginAuditionCursor;
      previousPluginAuditionLoops = activePluginAuditionLoops;
      activePluginAuditionBuffer = audition;
      activePluginAuditionLoops = pluginAuditionLoopRequested.load();
      pluginAuditionCursor = 0;
      pluginAuditionTransitionTotal = 4096;
      pluginAuditionTransitionRemaining =
          previousPluginAuditionBuffer ? pluginAuditionTransitionTotal : 0;
    }

    const int sourceSamples = activePluginAuditionBuffer->getNumSamples();
    const int sourceChannels = activePluginAuditionBuffer->getNumChannels();
    if (sourceSamples <= 0 || sourceChannels <= 0)
      return true;

    // Audition snippets are normally mono.  A host still supplies a stereo
    // (or wider) output buffer, so mirror a mono snippet to every output
    // channel instead of leaving everything after channel 0 silent.
    const int channels = sourceChannels == 1
                             ? numChannels
                             : std::min(numChannels, sourceChannels);

    auto renderLoopSample = [](const juce::AudioBuffer<float> &source,
                               juce::int64 cursor, int channel, bool loop) {
      const int length = source.getNumSamples();
      if (!loop) // played once: silence after the end
        return cursor < length ? source.getSample(channel, static_cast<int>(cursor))
                               : 0.0f;
      const int overlap = std::min(8192, std::max(1, length / 2));
      const int overlapStart = length - overlap;
      const int position = static_cast<int>(cursor);
      float value = source.getSample(channel, position);
      if (position >= overlapStart) {
        const float t = static_cast<float>(position - overlapStart) / overlap;
        value = value * std::cos(t * juce::MathConstants<float>::halfPi) +
                source.getSample(channel, position - overlapStart) *
                    std::sin(t * juce::MathConstants<float>::halfPi);
      }
      return value;
    };
    auto advanceLoopCursor = [](const juce::AudioBuffer<float> &source,
                                juce::int64 &cursor, bool loop) {
      const int length = source.getNumSamples();
      if (!loop) {
        if (cursor < length)
          ++cursor;
        return;
      }
      const int overlap = std::min(8192, std::max(1, length / 2));
      if (++cursor >= length)
        cursor -= length - overlap;
    };

    for (int sample = 0; sample < numSamples; ++sample) {
      for (int ch = 0; ch < channels; ++ch) {
        const int sourceChannel = sourceChannels == 1 ? 0 : ch;
        float value = renderLoopSample(*activePluginAuditionBuffer,
                                       pluginAuditionCursor, sourceChannel,
                                       activePluginAuditionLoops);
        if (pluginAuditionTransitionRemaining > 0 &&
            previousPluginAuditionBuffer &&
            (previousPluginAuditionBuffer->getNumChannels() == 1 ||
             ch < previousPluginAuditionBuffer->getNumChannels())) {
          const int previousSourceChannel =
              previousPluginAuditionBuffer->getNumChannels() == 1 ? 0 : ch;
          const float oldValue = renderLoopSample(
              *previousPluginAuditionBuffer, previousPluginAuditionCursor,
              previousSourceChannel, previousPluginAuditionLoops);
          const float t = 1.0f - static_cast<float>(pluginAuditionTransitionRemaining) /
                                      static_cast<float>(pluginAuditionTransitionTotal);
          value = oldValue * std::cos(t * juce::MathConstants<float>::halfPi) +
                  value * std::sin(t * juce::MathConstants<float>::halfPi);
        }
        buffer.setSample(ch, sample, value);
      }
      advanceLoopCursor(*activePluginAuditionBuffer, pluginAuditionCursor,
                        activePluginAuditionLoops);
      if (pluginAuditionTransitionRemaining > 0 && previousPluginAuditionBuffer)
        advanceLoopCursor(*previousPluginAuditionBuffer,
                          previousPluginAuditionCursor,
                          previousPluginAuditionLoops);
      if (pluginAuditionTransitionRemaining > 0)
        --pluginAuditionTransitionRemaining;
    }
    return true;
  }

  if (!realtimeProcessor.isReady())
    return false;

  const double srNow = getHostSampleRate();
  const double sr = srNow > 0.0 ? srNow : 44100.0;
  const auto startSample = static_cast<juce::int64>(
      std::llround(pluginPreview.startSeconds.load() * sr));
  const auto endSample = static_cast<juce::int64>(
      std::llround(pluginPreview.endSeconds.load() * sr));
  const juce::int64 total = endSample - startSample;

  // Active but nothing (more) to play: hold silence until re-triggered or
  // stopped. This mirrors the ARA editor renderer's play-once behaviour.
  buffer.clear();
  if (total <= 0 || pluginPreviewCursor >= total)
    return true;

  // Read the synthesized timeline at the absolute preview position. isPlaying
  // is false so the realtime processor treats this as a one-shot render and
  // does not disturb its streaming cursor.
  const juce::int64 readStart = startSample + pluginPreviewCursor;
  juce::AudioPlayHead::PositionInfo pos;
  pos.setTimeInSamples(readStart);
  pos.setTimeInSeconds(static_cast<double>(readStart) / sr);
  pos.setIsPlaying(false);

  juce::AudioBuffer<float> silentInput(numChannels, numSamples);
  silentInput.clear();
  juce::AudioBuffer<float> rendered(numChannels, numSamples);
  rendered.clear();
  if (!realtimeProcessor.processBlock(silentInput, rendered, &pos))
    return true; // not ready / no data -> silence

  const int toCopy = static_cast<int>(
      std::min<juce::int64>(numSamples, total - pluginPreviewCursor));
  for (int ch = 0; ch < numChannels; ++ch)
    buffer.copyFrom(ch, 0, rendered, ch, 0, toCopy);

  pluginPreviewCursor += toCopy;
  return true;
}

void PitchNetAudioProcessor::disarmCaptureUi() {
  // One-shot message-thread notification, not a polling timer.
  triggerAsyncUpdate();
  if (!mainComponent)
    return;

  juce::Component::SafePointer<juce::Component> safeMain(
      mainComponent->getComponent());
  juce::MessageManager::callAsync([safeMain]() {
    if (auto *view = dynamic_cast<IMainView *>(safeMain.getComponent()))
      view->updateRecordArmState(false);
  });
}

void PitchNetAudioProcessor::dispatchFinalizedCapture(bool targetedRange) {
  CAPTURE_DIAG("take finalized in processBlock: targeted=" +
               juce::String((int)targetedRange) +
               " editor=" + juce::String((int)(mainComponent != nullptr)));
  pendingFinalizeMask.fetch_or(targetedRange ? 1u : 2u,
                               std::memory_order_acq_rel);
  if (juce::MessageManager::getInstanceWithoutCreating() != nullptr)
    captureTakeLauncher.triggerAsyncUpdate();
}

bool PitchNetAudioProcessor::adoptFinalizedCaptureTake(bool *outTargeted) {
  if (outTargeted != nullptr)
    *outTargeted = false;
  if (!multiRegionCapture)
    return false;
  bool drainedFinalized = false;
  multiRegionCapture->drainCapturedChunks(nullptr, &drainedFinalized,
                                          outTargeted);
  return drainedFinalized;
}

void PitchNetAudioProcessor::storePendingCaptureTake(
    juce::AudioBuffer<float> audio, double sampleRate,
    double timelineOffsetSeconds) {
  if (audio.getNumSamples() <= 0 || sampleRate <= 0.0)
    return;
  std::uint64_t id = 0;
  {
    const juce::ScopedLock lock(pendingCaptureTakeLock);
    PendingCaptureTake take;
    take.audio =
        std::make_shared<const juce::AudioBuffer<float>>(std::move(audio));
    take.sampleRate = sampleRate;
    take.timelineOffsetSeconds = std::max(0.0, timelineOffsetSeconds);
    take.id = id = nextPendingCaptureTakeId++;
    pendingCaptureTake = std::move(take);
  }
  // The state blob must change now that it carries the take.
  {
    const juce::ScopedLock sl(stateCacheLock);
    cachedPluginStateKey = 0;
  }
  CAPTURE_DIAG("pending take stored id=" + juce::String((juce::int64)id) +
               " sr=" + juce::String(sampleRate) +
               " offset=" + juce::String(timelineOffsetSeconds, 3));
  captureTakeLauncher.triggerAsyncUpdate();
}

void PitchNetAudioProcessor::enqueueDirtyCaptureRegions(
    double minSecondsToKeep,
    std::optional<AnalysisModeState> modeOverride,
    bool replaceFirstRegion) {
  if (!multiRegionCapture)
    return;
  auto dirty = multiRegionCapture->getDirtyRegions(minSecondsToKeep);
  {
    const juce::ScopedLock ql(captureQueueLock);
    if (replaceFirstRegion) {
      const auto batchId = nextReanalyzeBatchId++;
      dirtyRegionQueue.clear();
      activeDirtyItem.reset();
      for (size_t i = 0; i < dirty.size(); ++i) {
        dirtyRegionQueue.push_back(QueuedDirtyRegion{
            std::move(dirty[i]), modeOverride, i == 0, batchId});
      }
    } else {
      std::set<std::uint64_t> staleReplaceBatches;
      for (auto &item : dirty) {
        if (activeDirtyItem.has_value() &&
            activeDirtyItem->startSample == item.startSample &&
            activeDirtyItem->generation == item.generation) {
          continue;
        }
        bool inheritedReplace = false;
        std::optional<AnalysisModeState> inheritedMode = modeOverride;
        std::uint64_t inheritedBatchId = 0;

        for (auto it = dirtyRegionQueue.begin(); it != dirtyRegionQueue.end();) {
          const bool overlaps = it->item.startSample < item.endSample &&
                                it->item.endSample > item.startSample;
          const bool stale = !multiRegionCapture->isRegionCurrentAndDirty(
              it->item.startSample, it->item.generation);
          if (!overlaps && !stale) {
            ++it;
            continue;
          }
          if (overlaps && it->reanalyzeBatchId != 0) {
            inheritedBatchId = it->reanalyzeBatchId;
            if (!inheritedMode.has_value())
              inheritedMode = it->modeOverride;
            if (it->replaceWholeProject &&
                it->reanalyzeBatchId != lastCommittedReplaceBatchId)
              inheritedReplace = true;
          } else if (stale && it->replaceWholeProject &&
                     it->reanalyzeBatchId != 0 &&
                     it->reanalyzeBatchId != lastCommittedReplaceBatchId) {
            staleReplaceBatches.insert(it->reanalyzeBatchId);
          }
          it = dirtyRegionQueue.erase(it);
        }

        if (activeDirtyItem.has_value() &&
            activeDirtyItem->batchId != 0 &&
            (inheritedBatchId == 0 ||
             inheritedBatchId == activeDirtyItem->batchId) &&
            activeDirtyItem->startSample < item.endSample &&
            activeDirtyItem->endSample > item.startSample) {
          inheritedBatchId = activeDirtyItem->batchId;
          if (!inheritedMode.has_value())
            inheritedMode = activeDirtyItem->modeOverride;
          if (activeDirtyItem->replaceWholeProject &&
              activeDirtyItem->batchId != lastCommittedReplaceBatchId)
            inheritedReplace = true;
        }

        if (inheritedReplace) {
          dirtyRegionQueue.push_front(QueuedDirtyRegion{
              std::move(item), inheritedMode, true, inheritedBatchId});
        } else if (inheritedBatchId != 0) {
          auto insertPos = std::find_if(
              dirtyRegionQueue.begin(), dirtyRegionQueue.end(),
              [](const QueuedDirtyRegion &q) { return q.reanalyzeBatchId == 0; });
          dirtyRegionQueue.insert(
              insertPos, QueuedDirtyRegion{std::move(item), inheritedMode, false,
                                           inheritedBatchId});
        } else {
          dirtyRegionQueue.push_back(QueuedDirtyRegion{
              std::move(item), inheritedMode, false, 0});
        }
      }
      for (const auto batchId : staleReplaceBatches) {
        if (batchId == lastCommittedReplaceBatchId)
          continue;
        const bool alreadyHasReplace = std::any_of(
            dirtyRegionQueue.begin(), dirtyRegionQueue.end(),
            [batchId](const QueuedDirtyRegion &q) {
              return q.reanalyzeBatchId == batchId && q.replaceWholeProject;
            });
        if (alreadyHasReplace)
          continue;
        auto it = std::find_if(
            dirtyRegionQueue.begin(), dirtyRegionQueue.end(),
            [batchId](const QueuedDirtyRegion &q) {
              return q.reanalyzeBatchId == batchId;
            });
        if (it != dirtyRegionQueue.end()) {
          auto promoted = std::move(*it);
          dirtyRegionQueue.erase(it);
          promoted.replaceWholeProject = true;
          dirtyRegionQueue.push_front(std::move(promoted));
        }
      }
    }
  }
  multiRegionCapture->publishPlaybackSnapshot(getHostSampleRate());
  if (multiRegionCapture->hasRetiredSnapshots())
    setCaptureDrainTimerRunning(true);
}

void PitchNetAudioProcessor::pumpDirtyCaptureRegionQueue() {
  QueuedDirtyRegion next;
  bool haveNext = false;
  {
    const juce::ScopedLock ql(captureQueueLock);
    if (dirtyRegionAnalysisActive)
      return;
    if (araAnalysisController && araAnalysisController->isLoading()) {
      if (!dirtyRegionQueue.empty())
        setCaptureDrainTimerRunning(true);
      return;
    }

    constexpr std::int64_t kMaxAnalysisProjectSamples = 86400000LL; // ~30 min @ 48 kHz
    while (!dirtyRegionQueue.empty()) {
      auto candidate = std::move(dirtyRegionQueue.front());
      dirtyRegionQueue.pop_front();
      if (candidate.item.rawAudio.getNumSamples() <= 0 ||
          candidate.item.sampleRate <= 0.0 ||
          (multiRegionCapture &&
           !multiRegionCapture->isRegionCurrentAndDirty(
               candidate.item.startSample, candidate.item.generation))) {
        if (candidate.replaceWholeProject && candidate.reanalyzeBatchId != 0 &&
            candidate.reanalyzeBatchId != lastCommittedReplaceBatchId &&
            !dirtyRegionQueue.empty() &&
            dirtyRegionQueue.front().reanalyzeBatchId ==
                candidate.reanalyzeBatchId) {
          dirtyRegionQueue.front().replaceWholeProject = true;
        }
        continue;
      }
      const double candOffsetSec =
          static_cast<double>(candidate.item.startSample) /
          candidate.item.sampleRate;
      const double candEstEnd =
          candOffsetSec * static_cast<double>(SAMPLE_RATE) +
          (static_cast<double>(candidate.item.rawAudio.getNumSamples()) *
           static_cast<double>(SAMPLE_RATE) /
           std::max(1.0, candidate.item.sampleRate));
      if (!std::isfinite(candOffsetSec) || candOffsetSec < 0.0 ||
          !std::isfinite(candEstEnd) ||
          candEstEnd > static_cast<double>(kMaxAnalysisProjectSamples)) {
        CAPTURE_DIAG("pumpDirtyCaptureRegionQueue: region exceeds contiguous analysis ceiling");
        if (candidate.replaceWholeProject && candidate.reanalyzeBatchId != 0 &&
            candidate.reanalyzeBatchId != lastCommittedReplaceBatchId) {
          const bool hasReplacement =
              !dirtyRegionQueue.empty() &&
              dirtyRegionQueue.front().reanalyzeBatchId ==
                  candidate.reanalyzeBatchId &&
              dirtyRegionQueue.front().replaceWholeProject;
          if (!hasReplacement) {
            dirtyRegionQueue.erase(
                std::remove_if(dirtyRegionQueue.begin(), dirtyRegionQueue.end(),
                               [bid = candidate.reanalyzeBatchId](
                                   const QueuedDirtyRegion &q) {
                                 return q.reanalyzeBatchId == bid;
                               }),
                dirtyRegionQueue.end());
          }
        }
        continue;
      }
      next = std::move(candidate);
      dirtyRegionAnalysisActive = true;
      activeDirtyItem = ActiveDirtyItem{
          next.item.startSample, next.item.endSample, next.item.generation,
          next.reanalyzeBatchId, next.modeOverride, next.replaceWholeProject};
      haveNext = true;
      break;
    }

    if (!haveNext) {
      activeDirtyItem.reset();
      const bool controllerLoading =
          araAnalysisController && araAnalysisController->isLoading();
      if (!controllerLoading)
        araAnalysisLoading.store(false, std::memory_order_release);
      bool hasPendingTake = false;
      {
        const juce::ScopedLock lock(pendingCaptureTakeLock);
        hasPendingTake =
            pendingCaptureTake && !pendingCaptureTake->analysisStarted;
      }
      if (hasPendingTake &&
          juce::MessageManager::getInstanceWithoutCreating() != nullptr) {
        captureTakeLauncher.triggerAsyncUpdate();
      } else if (!controllerLoading && !hasPendingTake && mainComponent) {
        if (auto *mm = juce::MessageManager::getInstanceWithoutCreating();
            mm != nullptr && mm->isThisTheMessageThread())
          mainComponent->hideAnalysisProgress();
      }
      return;
    }
  }

  const double offsetSeconds =
      static_cast<double>(next.item.startSample) / next.item.sampleRate;
  auto rawAudioCopy = next.item.rawAudio;
  const double regionRate = next.item.sampleRate;
  requestCapturedAudioAnalysis(rawAudioCopy, regionRate, offsetSeconds, 0,
                               next.modeOverride, std::move(next.item),
                               next.replaceWholeProject, next.reanalyzeBatchId);
}

void PitchNetAudioProcessor::syncMultiRegionProcessedAudio(
    const Project &project) {
  if (!multiRegionCapture || multiRegionCapture->getRegionCount() == 0)
    return;
  multiRegionCapture->syncProcessedAudioFromProject(project);
  multiRegionCapture->publishPlaybackSnapshot(getHostSampleRate());
  if (multiRegionCapture->hasRetiredSnapshots())
    setCaptureDrainTimerRunning(true);
}

void PitchNetAudioProcessor::handleCaptureTakeLauncher() {
  if (const auto clearGen =
          pendingEmptyProjectClearGen.exchange(0, std::memory_order_acq_rel);
      clearGen != 0 &&
      clearGen == stateRestoreGeneration.load(std::memory_order_acquire)) {
    const juce::ScopedLock psl(processorStateLock);
    if (araAnalysisController)
      araAnalysisController->setProject(nullptr);
    if (mainComponent != nullptr) {
      auto displaced = mainComponent->exchangeProject(nullptr);
      juce::ignoreUnused(displaced);
    }
    realtimeProcessor.setProject(nullptr);
    refreshAtomicHasCachedProject();
  }
  if (finalizeCaptureOnMessageThread.exchange(false))
    finalizeCaptureForHostStop();
  if (pendingRecordingUiStatus.exchange(false, std::memory_order_acq_rel) &&
      mainComponent && multiRegionCapture &&
      multiRegionCapture->getState() ==
          pitchnet::capture::CaptureState::Capturing)
    mainComponent->setStatusMessage(TR("progress.recording"));
  if (pendingDisarmUi.exchange(false, std::memory_order_acq_rel) &&
      !isCaptureArmed())
    disarmCaptureUi();

  std::vector<pitchnet::capture::DrainedChunk> drained;
  bool drainedFinalized = false;
  bool drainedTargeted = false;
  if (multiRegionCapture) {
    multiRegionCapture->drainCapturedChunks(&drained, &drainedFinalized,
                                            &drainedTargeted);
    multiRegionCapture->reclaimRetiredSnapshots();
    const auto drops = multiRegionCapture->getDroppedBlockCount();
    if (drops > lastReportedDroppedBlocks) {
      lastReportedDroppedBlocks = drops;
      CAPTURE_DIAG("capture dropped blocks=" + juce::String((juce::int64)drops));
      if (mainComponent)
        mainComponent->setStatusMessage(TR("progress.capture_limit"));
    }
  }

  if (mainComponent && !drained.empty()) {
    for (const auto &chunk : drained) {
      if (chunk.audio.getNumSamples() <= 0 || chunk.sampleRate <= 0.0)
        continue;
      if (liveCaptureUiState->sentSamples.load() == 0) {
        const double startSec =
            static_cast<double>(chunk.hostStartSample) / chunk.sampleRate;
        mainComponent->beginLiveRecording(chunk.sampleRate, startSec);
      }
      mainComponent->appendLiveRecordingAudio(chunk.audio);
      liveCaptureUiState->sentSamples.fetch_add(chunk.audio.getNumSamples());
    }
  }

  unsigned int mask =
      pendingFinalizeMask.exchange(0u, std::memory_order_acq_rel);
  if (drainedFinalized)
    mask |= (drainedTargeted ? 1u : 2u);
  if (mask != 0u) {
    enqueueDirtyCaptureRegions((mask & 1u) != 0u ? 0.0 : 0.5);
  }
  pumpDirtyCaptureRegionQueue();

  bool queueBusy = false;
  {
    const juce::ScopedLock ql(captureQueueLock);
    queueBusy = dirtyRegionAnalysisActive;
  }
  if (queueBusy ||
      (araAnalysisController && araAnalysisController->isLoading()))
    return;

  std::shared_ptr<const juce::AudioBuffer<float>> audio;
  double sampleRate = 0.0, offset = 0.0;
  std::uint64_t id = 0;
  {
    const juce::ScopedLock lock(pendingCaptureTakeLock);
    if (!pendingCaptureTake || pendingCaptureTake->analysisStarted)
      return;
    pendingCaptureTake->analysisStarted = true;
    audio = pendingCaptureTake->audio;
    sampleRate = pendingCaptureTake->sampleRate;
    offset = pendingCaptureTake->timelineOffsetSeconds;
    id = pendingCaptureTake->id;
  }
  requestCapturedAudioAnalysis(*audio, sampleRate, offset, id);
}

void PitchNetAudioProcessor::setNonRealtime(bool nonRealtime) noexcept {
  const bool wasNonRealtime = isNonRealtime();
  juce::AudioProcessor::setNonRealtime(nonRealtime);
  if (wasNonRealtime == nonRealtime)
    return; // some wrappers (VST3) call this on every block

  CAPTURE_DIAG(juce::String("setNonRealtime ") +
               (nonRealtime ? "true (offline render begins)"
                            : "false (offline render ended)") +
               " state=" + captureDiagStateName(multiRegionCapture->getState()) +
               " regions=" +
               juce::String(static_cast<int>(multiRegionCapture->getRegionCount())));

  // An offline render (Ableton freeze / bounce in place) that captured a take
  // has ended. Finish it on the message thread; finalizeCapture() is safe to
  // race against a transport-stopped block, exactly one caller wins.
  if (wasNonRealtime && !nonRealtime &&
      multiRegionCapture->getState() ==
          pitchnet::capture::CaptureState::Capturing) {
    finalizeCaptureOnMessageThread.store(true);
    if (juce::MessageManager::getInstanceWithoutCreating() != nullptr)
      captureTakeLauncher.triggerAsyncUpdate();
  }
}

bool PitchNetAudioProcessor::finalizeCaptureForHostStop(bool deferAnalysis,
                                                        bool *outTargeted) {
  if (outTargeted != nullptr)
    *outTargeted = false;
  if (!multiRegionCapture ||
      multiRegionCapture->getState() !=
          pitchnet::capture::CaptureState::Capturing)
    return false;

  CAPTURE_DIAG("finalizeCaptureForHostStop: regions=" +
               juce::String(static_cast<int>(multiRegionCapture->getRegionCount())) +
               " editor=" + juce::String((int)(mainComponent != nullptr)));
  bool finalized = false;
  bool targeted = false;
  {
    const juce::ScopedLock cl(captureControlLock);
    if (multiRegionCapture->finalizeCapture(&targeted)) {
      finalized = true;
      if (outTargeted != nullptr)
        *outTargeted = targeted;
      multiRegionCapture->drainCapturedChunks(nullptr);
    }
    lastCaptureUiState.store(multiRegionCapture->getState(),
                             std::memory_order_release);
  }
  if (finalized && !deferAnalysis) {
    if (auto *mm = juce::MessageManager::getInstanceWithoutCreating();
        mm != nullptr && mm->isThisTheMessageThread()) {
      enqueueDirtyCaptureRegions(targeted ? 0.0 : 0.5);
      pumpDirtyCaptureRegionQueue();
    } else {
      dispatchFinalizedCapture(targeted);
    }
  }
  if (auto *mm = juce::MessageManager::getInstanceWithoutCreating();
      mm != nullptr && mm->isThisTheMessageThread()) {
    disarmCaptureUi();
  } else {
    pendingDisarmUi.store(true, std::memory_order_release);
    if (mm != nullptr)
      captureTakeLauncher.triggerAsyncUpdate();
  }
  return finalized;
}

void PitchNetAudioProcessor::dispatchLiveCaptureUpdate() {}
bool PitchNetAudioProcessor::capturedTimelineHasEdits() const {
  const Project *project =
      mainComponent != nullptr ? mainComponent->getProject() : nullptr;
  if (project == nullptr)
    project = araAnalysisProjectSnapshot.get();
  if (project == nullptr)
    return false;
  if (project->isPolyphonic() || project->getPendingPolyphonicRestore() != nullptr)
    return !project->getPolyphonicEdits().empty();
  if (project->getGlobalPitchOffset() != 0.0f || project->getFormantShift() != 0.0f)
    return true;
  for (const auto &note : project->getNotes())
    if (!note.isRest() && !note.isNeutralForOriginalWaveform())
      return true;
  return false;
}

void PitchNetAudioProcessor::reanalyzeCapturedTimeline(const AnalysisModeState &next) {
  if (isCaptureArmed())
    return;
  if (multiRegionCapture && multiRegionCapture->getRegionCount() > 0) {
    const auto snaps = multiRegionCapture->getRegionSnapshots();
    if (!snaps.empty()) {
      multiRegionCapture->markRangeDirty(snaps.front().startSample,
                                         snaps.back().endSample);
      captureAnalysisJobId.fetch_add(1, std::memory_order_acq_rel);
      if (araAnalysisController)
        araAnalysisController->requestCancelLoading();
      {
        const juce::ScopedLock ql(captureQueueLock);
        dirtyRegionAnalysisActive = false;
        activeDirtyItem.reset();
      }
      enqueueDirtyCaptureRegions(0.0, next, /*replaceFirstRegion=*/true);
      pumpDirtyCaptureRegionQueue();
      return;
    }
  }
  juce::AudioBuffer<float> buffer;
  int rate = 0;
  double offset = 0.0;
  bool readyToAnalyze = false;
  {
    const juce::ScopedLock psl(processorStateLock);
    const Project *project =
        mainComponent != nullptr ? mainComponent->getProject() : nullptr;
    if (project == nullptr)
      project = araAnalysisProjectSnapshot.get();
    if (project == nullptr)
      return;
    const auto &audioData = project->getAudioData();
    rate = audioData.sampleRate;
    // The takes as recorded: a polyphonic take's own channels, else the
    // original (the host's channels for a vocal timeline).
    const auto take = project->getPolyphonicTake();
    const auto &recorded = take != nullptr && take->source.getNumSamples() > 0
                               ? take->source
                               : audioData.originalWaveform.getNumSamples() > 0
                                     ? audioData.originalWaveform
                                     : audioData.waveform;
    offset = std::max(0.0, audioData.timelineOffsetSeconds);
    const int first = juce::jlimit(
        0, recorded.getNumSamples(), static_cast<int>(std::llround(offset * rate)));
    const int length = recorded.getNumSamples() - first;
    if (rate <= 0 || length <= 0)
      return;
    buffer.setSize(recorded.getNumChannels(), length);
    for (int ch = 0; ch < recorded.getNumChannels(); ++ch)
      buffer.copyFrom(ch, 0, recorded, ch, first, length);
    readyToAnalyze = true;
  }
  if (readyToAnalyze)
    requestCapturedAudioAnalysis(buffer, static_cast<double>(rate), offset, 0, next);
}

std::unique_ptr<Project> PitchNetAudioProcessor::placePolyphonicCapture(
    const Project *previous, const Project &capture, double timelineOffsetSeconds) {
  constexpr std::int64_t kMaxAnalysisProjectSamples = 86400000LL; // ~30 min @ 48 kHz
  const auto take = capture.getPolyphonicTake();
  if (!take || !take->analysis)
    return nullptr;
  const auto &analysis = *take->analysis;
  const int hop = std::max(1, analysis.params.hop);
  const int rate = std::max(1, capture.getAudioData().sampleRate);
  if (!std::isfinite(timelineOffsetSeconds) || timelineOffsetSeconds < 0.0)
    return nullptr;
  const double offsetSamplesD = timelineOffsetSeconds * static_cast<double>(rate);
  if (!std::isfinite(offsetSamplesD) ||
      offsetSamplesD > static_cast<double>(kMaxAnalysisProjectSamples))
    return nullptr;
  const std::int64_t offsetSamples64 =
      std::max<std::int64_t>(0, static_cast<std::int64_t>(std::llround(offsetSamplesD)));
  const int captureSamples = take->source.getNumSamples();
  const auto &capAudio = capture.getAudioData();
  const int maxCaptureLen = std::max({captureSamples,
                                      capAudio.waveform.getNumSamples(),
                                      capAudio.originalWaveform.getNumSamples()});
  if (offsetSamples64 < 0 || offsetSamples64 > kMaxAnalysisProjectSamples ||
      maxCaptureLen > kMaxAnalysisProjectSamples - offsetSamples64)
    return nullptr;
  auto placed = std::make_unique<Project>(previous != nullptr ? *previous : capture);
  const int offsetSamples = static_cast<int>(offsetSamples64);
  // Notes move by whole frames; their masks are rebuilt below from the placed
  // audio, so a fraction of a frame does not misplace what they claim.
  const int offsetFrames =
      static_cast<int>(std::llround(offsetSamples / static_cast<double>(hop)));
  const int captureEndFrame =
      offsetFrames + (captureSamples + hop - 1) / hop + 1;

  // Copies `from` into `to` at `at`, growing it (and its channels) as needed.
  const auto paste = [](juce::AudioBuffer<float> &to, const juce::AudioBuffer<float> &from,
                        int at) {
    if (from.getNumSamples() <= 0)
      return;
    const int channels = std::max(to.getNumChannels(), from.getNumChannels());
    const int required = at + from.getNumSamples();
    if (to.getNumChannels() < channels || to.getNumSamples() < required) {
      juce::AudioBuffer<float> grown(channels, std::max(to.getNumSamples(), required));
      grown.clear();
      for (int ch = 0; ch < to.getNumChannels(); ++ch)
        grown.copyFrom(ch, 0, to, ch, 0, to.getNumSamples());
      // A mono timeline becoming stereo: its first channel on both sides.
      for (int ch = to.getNumChannels(); ch < channels && to.getNumChannels() > 0; ++ch)
        grown.copyFrom(ch, 0, to, 0, 0, to.getNumSamples());
      to = std::move(grown);
    }
    for (int ch = 0; ch < to.getNumChannels(); ++ch)
      to.copyFrom(ch, at, from, std::min(ch, from.getNumChannels() - 1), 0,
                  from.getNumSamples());
  };

  // The earlier timeline's notes (from its take or its saved form), minus
  // those the new take records over; their edits follow them.
  std::shared_ptr<const PolyphonicTake> previousTake =
      previous != nullptr ? previous->getPolyphonicTake() : nullptr;
  auto previousSaved = previous != nullptr ? previous->getPendingPolyphonicRestore() : nullptr;
  auto restore = std::make_shared<PolyphonicRestore>();
  restore->params = analysis.params;
  Project::PolyphonicEdits edits;
  if (previous != nullptr) {
    std::vector<polyphonic::Note> notes;
    std::vector<std::vector<float>> levels;
    if (previousSaved != nullptr) {
      notes = previousSaved->notes;
      levels = previousSaved->levels;
    } else if (previousTake != nullptr && previousTake->hasAnalysis()) {
      notes = previousTake->analysis->notes;
      levels = noteLevels(*previousTake);
    }
    const auto &previousEdits = previous->getPolyphonicEdits();
    std::vector<int> kept(notes.size(), -1); // old note -> new note, or -1
    for (size_t i = 0; i < notes.size(); ++i) {
      if (notes[i].startFrame < captureEndFrame && notes[i].endFrame >= offsetFrames)
        continue;
      kept[i] = static_cast<int>(restore->notes.size());
      if (const auto it = previousEdits.find(static_cast<int>(i)); it != previousEdits.end())
        edits[static_cast<int>(restore->notes.size())] = it->second;
      restore->notes.push_back(notes[i]);
      restore->levels.push_back(i < levels.size() ? levels[i] : std::vector<float>{});
    }
    // Copies (pasted notes) of the notes kept stay, of the notes recorded over go.
    for (const auto &[key, edit] : previousEdits)
      if (polyphonic::isCopyKey(key))
        edits[key] = edit;
    polyphonic::remapCopies(edits, [&kept](int source) {
      return source < static_cast<int>(kept.size()) ? kept[static_cast<size_t>(source)] : -1;
    });
  }
  const auto captureLevels = noteLevels(*take);
  for (size_t i = 0; i < analysis.notes.size(); ++i) {
    auto note = analysis.notes[i];
    note.startFrame += offsetFrames;
    note.endFrame += offsetFrames;
    restore->notes.push_back(std::move(note));
    restore->levels.push_back(i < captureLevels.size() ? captureLevels[i]
                                                       : std::vector<float>{});
  }

  // The timeline's audio: the take's channels, the mono mix shown and its
  // original, and the playback (the earlier render with the new take raw).
  juce::AudioBuffer<float> source;
  if (previousTake != nullptr && previousTake->source.getNumSamples() > 0)
    source.makeCopyOf(previousTake->source);
  else if (previous != nullptr)
    source.makeCopyOf(previous->getAudioData().originalWaveform);
  paste(source, take->source, offsetSamples);

  auto &audioData = placed->getAudioData();
  const auto &captureAudio = capture.getAudioData();
  if (previous == nullptr) {
    audioData.waveform.setSize(1, 0);
    audioData.originalWaveform.setSize(1, 0);
  }
  paste(audioData.waveform, captureAudio.waveform, offsetSamples);
  paste(audioData.originalWaveform,
        captureAudio.originalWaveform.getNumSamples() > 0 ? captureAudio.originalWaveform
                                                          : captureAudio.waveform,
        offsetSamples);
  audioData.sampleRate = rate;
  audioData.timelineOffsetSeconds =
      previous != nullptr ? std::min(std::max(0.0, audioData.timelineOffsetSeconds),
                                     std::max(0.0, timelineOffsetSeconds))
                          : std::max(0.0, timelineOffsetSeconds);
  if (previous != nullptr && previous->getPolyphonicPlayback() != nullptr) {
    auto playback = std::make_shared<juce::AudioBuffer<float>>();
    playback->makeCopyOf(*previous->getPolyphonicPlayback());
    paste(*playback, take->source, offsetSamples);
    placed->setPolyphonicPlayback(std::move(playback));
  } else {
    placed->setPolyphonicPlayback(nullptr);
  }

  // Drawn and editable at once; the masks of the whole timeline are rebuilt
  // in the background (startCapturePolyphonicRestore).
  auto restoring = makeRestoringTake(*restore, source.getNumSamples());
  restoring->source = std::move(source);
  restoring->sourceRate = static_cast<double>(rate);
  placed->setAnalysisMode(capture.getAnalysisMode());
  placed->setPendingPolyphonicRestore(restore);
  placed->setPolyphonicTake(std::move(restoring));
  placed->setPolyphonicEdits(std::move(edits));
  placed->clearNotes();
  return placed;
}

void PitchNetAudioProcessor::preparePolyphonicCaptureProject(Project &project) {
  // A timeline read from the plug-in state: its saved notes are drawn at once
  // and the saved render plays; the masks are rebuilt from the saved
  // original (mono) by startCapturePolyphonicRestore.
  const auto pending = project.getPendingPolyphonicRestore();
  if (pending == nullptr || project.getPolyphonicTake() != nullptr)
    return;
  // Its stereo channels and render when the state kept them
  // (ProjectSerializer), else the mono original and render.
  const auto &audioData = project.getAudioData();
  const auto &original = pending->channels != nullptr ? *pending->channels
                         : audioData.originalWaveform.getNumSamples() > 0
                             ? audioData.originalWaveform
                             : audioData.waveform;
  auto restoring = makeRestoringTake(*pending, original.getNumSamples());
  restoring->source.makeCopyOf(original);
  restoring->sourceRate = static_cast<double>(std::max(1, audioData.sampleRate));
  project.setPolyphonicTake(std::move(restoring));
  if (!project.getPolyphonicEdits().empty()) {
    if (pending->playback != nullptr)
      project.setPolyphonicPlayback(pending->playback);
    else if (audioData.waveform.getNumSamples() > 0) {
      auto playback = std::make_shared<juce::AudioBuffer<float>>();
      playback->makeCopyOf(audioData.waveform);
      project.setPolyphonicPlayback(std::move(playback));
    }
  }
}

void PitchNetAudioProcessor::startCapturePolyphonicRestore() {
  auto *project = araAnalysisProjectSnapshot.get();
  if (project == nullptr)
    return;
  const auto pending = project->getPendingPolyphonicRestore();
  const auto take = project->getPolyphonicTake();
  if (pending == nullptr || take == nullptr || !take->restoring ||
      take->source.getNumSamples() == 0)
    return;
  auto source = std::make_shared<juce::AudioBuffer<float>>();
  source->makeCopyOf(take->source);
  const double rate = take->sourceRate > 0.0 ? take->sourceRate
                                             : static_cast<double>(SAMPLE_RATE);
  if (!polyphonicRestorePool)
    polyphonicRestorePool = std::make_unique<juce::ThreadPool>(1);
  auto cancel = polyphonicRestoreCancel;
  polyphonicRestorePool->addJob(
      [gate = lifetimeGate, pending, source, rate, cancel]() {
        auto restored = EditorController::restorePolyphonicTake(
            *pending, std::move(*source), rate, cancel.get());
        if (cancel->load())
          return;
        juce::MessageManager::callAsync([gate, pending, restored, cancel]() {
          if (cancel->load() || !gate ||
              !gate->alive.load(std::memory_order_acquire))
            return;
          std::lock_guard<std::mutex> execLock(gate->execMutex);
          if (cancel->load() || !gate->alive.load(std::memory_order_acquire) ||
              gate->owner == nullptr)
            return;
          auto *self = gate->owner;
          const juce::ScopedLock psl(self->processorStateLock);
          self->finishCapturePolyphonicRestore(pending, restored);
        });
      });
}

void PitchNetAudioProcessor::finishCapturePolyphonicRestore(
    std::shared_ptr<const PolyphonicRestore> pending,
    std::shared_ptr<const PolyphonicTake> restored) {
  if (restored == nullptr)
    return; // stays drawn from its notes; renders nothing until analysed again
  // Every copy of the timeline still waiting for these masks takes them;
  // edits made meanwhile stay.
  Project *ui = mainComponent != nullptr ? mainComponent->getProject() : nullptr;
  Project *candidates[] = {araAnalysisProjectSnapshot.get(),
                           araAnalysisController ? araAnalysisController->getProject()
                                                 : nullptr,
                           ui};
  bool landed = false;
  for (auto *project : candidates) {
    if (project == nullptr || project->getPendingPolyphonicRestore() != pending)
      continue;
    project->setPolyphonicTake(restored);
    project->setPendingPolyphonicRestore(nullptr);
    landed = true;
  }
  if (!landed)
    return;
  invalidateAraAnalysisProjectJson();
  if (ui != nullptr)
    if (auto *component = mainComponent->getComponent())
      component->repaint();
  if (polyphonicRenderAfterRestore.erase(juce::String()) > 0) {
    if (ui != nullptr)
      requestPluginProjectRender(*ui);
    else if (araAnalysisProjectSnapshot)
      requestPluginProjectRender(*araAnalysisProjectSnapshot);
  }
  publishGhostNoteSummary();
}

void PitchNetAudioProcessor::requestCapturedAudioAnalysis(
    const juce::AudioBuffer<float> &buffer, double sampleRate,
    double timelineOffsetSeconds, std::uint64_t pendingTakeId,
    std::optional<AnalysisModeState> mode,
    std::optional<pitchnet::capture::DirtyRegionWorkItem> dirtyRegionItem,
    bool replaceWholeProject, std::uint64_t reanalyzeBatchId) {
  CAPTURE_DIAG("requestCapturedAudioAnalysis: samples=" +
               juce::String(buffer.getNumSamples()) +
               " sr=" + juce::String(sampleRate) +
               " offset=" + juce::String(timelineOffsetSeconds) +
               " editor=" + juce::String((int)(mainComponent != nullptr)));
  constexpr std::int64_t kMaxAnalysisProjectSamples = 86400000LL; // ~30 min @ 48 kHz
  const auto abortBatchLocked = [this, replaceWholeProject, reanalyzeBatchId]() {
    dirtyRegionAnalysisActive = false;
    activeDirtyItem.reset();
    if (replaceWholeProject && reanalyzeBatchId != 0 &&
        reanalyzeBatchId != lastCommittedReplaceBatchId) {
      const bool hasReplacement =
          !dirtyRegionQueue.empty() &&
          dirtyRegionQueue.front().reanalyzeBatchId == reanalyzeBatchId &&
          dirtyRegionQueue.front().replaceWholeProject;
      if (!hasReplacement) {
        dirtyRegionQueue.erase(
            std::remove_if(dirtyRegionQueue.begin(), dirtyRegionQueue.end(),
                           [reanalyzeBatchId](const QueuedDirtyRegion &q) {
                             return q.reanalyzeBatchId == reanalyzeBatchId;
                           }),
            dirtyRegionQueue.end());
      }
    }
  };
  const bool validOffset =
      std::isfinite(timelineOffsetSeconds) && timelineOffsetSeconds >= 0.0;
  const double estEndSamples =
      validOffset
          ? timelineOffsetSeconds * static_cast<double>(SAMPLE_RATE) +
                (static_cast<double>(buffer.getNumSamples()) *
                 static_cast<double>(SAMPLE_RATE) / std::max(1.0, sampleRate))
          : -1.0;
  if (buffer.getNumSamples() <= 0 || sampleRate <= 0.0 || !validOffset ||
      !std::isfinite(estEndSamples) ||
      estEndSamples > static_cast<double>(kMaxAnalysisProjectSamples)) {
    if (!validOffset || !std::isfinite(estEndSamples) ||
        estEndSamples > static_cast<double>(kMaxAnalysisProjectSamples)) {
      CAPTURE_DIAG("requestCapturedAudioAnalysis: offset/length exceeds contiguous analysis ceiling");
    }
    if (dirtyRegionItem.has_value()) {
      const juce::ScopedLock ql(captureQueueLock);
      abortBatchLocked();
    }
    pumpDirtyCaptureRegionQueue();
    return;
  }

  std::uint64_t jobId = 0;
  std::shared_ptr<Project> previousCapturedProject;
  EditorController *analysisCtrl = nullptr;
  const bool shouldReplace =
      replaceWholeProject || (!dirtyRegionItem.has_value() && mode.has_value());
  {
    const juce::ScopedLock psl(processorStateLock);
    jobId = captureAnalysisJobId.fetch_add(1, std::memory_order_acq_rel) + 1;

    // Analysis is asynchronous. Preserve the completed regions now rather than
    // trying to recover them from mutable UI/controller state in the callback.
    if (!shouldReplace) {
      if (mainComponent) {
        if (auto *current = mainComponent->getProject();
            current && current->getAudioData().waveform.getNumSamples() > 0)
          previousCapturedProject = std::make_shared<Project>(*current);
      }
      if (!previousCapturedProject && araAnalysisProjectSnapshot &&
          araAnalysisProjectSnapshot->getAudioData().waveform.getNumSamples() > 0)
        previousCapturedProject = std::make_shared<Project>(*araAnalysisProjectSnapshot);
    }

    if (!araAnalysisController)
      araAnalysisController = makeAnalysisController();
    analysisCtrl = araAnalysisController.get();
  }
  juce::ignoreUnused(analysisCtrl);

  // Keep existing snapshot, readiness, timeline offset, and undo history intact
  // until the new analysis commits so cancellations or superseded jobs never
  // wipe the last good project in headless mode.
  araAnalysisLoading.store(true, std::memory_order_release);

  if (mainComponent) {
    mainComponent->setStatusMessage(TR("progress.analyzing"));
    mainComponent->showAnalysisProgress(0.0);
  }

  // The take's channels for the polyphonic engine, and the instance's mode:
  // the first capture's (classified) or the user's, sticky for later takes so
  // one timeline never mixes vocal and polyphonic analyses.
  EditorController::HostAnalysisOptions captureOptions;
  {
    auto channels = std::make_shared<juce::AudioBuffer<float>>();
    channels->makeCopyOf(buffer);
    captureOptions.takeChannels = std::move(channels);
  }
  if (mode.has_value()) {
    captureOptions.trackMode = mode->mode;
    captureOptions.trackDetector = mode->detector;
    captureOptions.trackModeUserChosen = mode->userChosen; // false: Auto
  } else if (previousCapturedProject &&
      previousCapturedProject->getAudioData().waveform.getNumSamples() > 0) {
    const auto &state = previousCapturedProject->getAnalysisMode();
    if (state.classified || state.userChosen) {
      captureOptions.trackMode = state.mode;
      captureOptions.trackDetector = state.detector;
      captureOptions.trackModeUserChosen = state.userChosen;
    }
  }

  captureOptions.onCancelled = [gate = lifetimeGate, jobId, shouldReplace,
                                  reanalyzeBatchId]() {
    if (!gate || !gate->alive.load(std::memory_order_acquire))
      return;
    std::lock_guard<std::mutex> execLock(gate->execMutex);
    if (!gate->alive.load(std::memory_order_acquire) || gate->owner == nullptr)
      return;
    auto *self = gate->owner;
    {
      const juce::ScopedLock ql(self->captureQueueLock);
      if (jobId == self->captureAnalysisJobId.load(std::memory_order_acquire)) {
        self->araAnalysisLoading.store(false, std::memory_order_release);
        self->dirtyRegionAnalysisActive = false;
        self->activeDirtyItem.reset();
        if (shouldReplace && reanalyzeBatchId != 0 &&
            reanalyzeBatchId != self->lastCommittedReplaceBatchId) {
          const bool hasReplacement =
              !self->dirtyRegionQueue.empty() &&
              self->dirtyRegionQueue.front().reanalyzeBatchId == reanalyzeBatchId &&
              self->dirtyRegionQueue.front().replaceWholeProject;
          if (!hasReplacement) {
            self->dirtyRegionQueue.erase(
                std::remove_if(self->dirtyRegionQueue.begin(),
                               self->dirtyRegionQueue.end(),
                               [reanalyzeBatchId](const QueuedDirtyRegion &q) {
                                 return q.reanalyzeBatchId == reanalyzeBatchId;
                               }),
                self->dirtyRegionQueue.end());
          }
        }
      } else if (!self->dirtyRegionAnalysisActive &&
                 self->dirtyRegionQueue.empty() &&
                 !(self->araAnalysisController &&
                   self->araAnalysisController->isLoading())) {
        self->araAnalysisLoading.store(false, std::memory_order_release);
      }
    }
    self->pumpDirtyCaptureRegionQueue();
    if (self->mainComponent && !self->hasQueuedDirtyRegions() &&
        !self->araAnalysisLoading.load(std::memory_order_acquire)) {
      self->mainComponent->hideAnalysisProgress();
    }
  };

  juce::Component::SafePointer<juce::Component> safeMainForProgress(
      mainComponent ? mainComponent->getComponent() : nullptr);

  araAnalysisController->setHostAudioAsync(
      buffer, sampleRate,
      [safeMainForProgress](double progress, const juce::String &msg) {
        juce::MessageManager::callAsync([safeMainForProgress, progress, msg]() {
          if (auto *view =
                  dynamic_cast<IMainView *>(safeMainForProgress.getComponent())) {
            view->setStatusMessage(msg);
            view->showAnalysisProgress(progress);
          }
        });
      },
      [gate = lifetimeGate, timelineOffsetSeconds, previousCapturedProject,
       pendingTakeId, jobId, dirtyRegionItem, shouldReplace,
       reanalyzeBatchId](const juce::AudioBuffer<float> &) {
        if (!gate || !gate->alive.load(std::memory_order_acquire))
          return;
        std::lock_guard<std::mutex> execLock(gate->execMutex);
        if (!gate->alive.load(std::memory_order_acquire) ||
            gate->owner == nullptr)
          return;
        auto *self = gate->owner;

        if (jobId != self->captureAnalysisJobId.load(std::memory_order_acquire)) {
          self->pumpDirtyCaptureRegionQueue();
          return;
        }

        auto failAndPump = [&]() {
          {
            const juce::ScopedLock ql(self->captureQueueLock);
            self->araAnalysisLoading.store(false, std::memory_order_release);
            self->dirtyRegionAnalysisActive = false;
            self->activeDirtyItem.reset();
            if (shouldReplace && reanalyzeBatchId != 0 &&
                reanalyzeBatchId != self->lastCommittedReplaceBatchId) {
              const bool hasReplacement =
                  !self->dirtyRegionQueue.empty() &&
                  self->dirtyRegionQueue.front().reanalyzeBatchId ==
                      reanalyzeBatchId &&
                  self->dirtyRegionQueue.front().replaceWholeProject;
              if (!hasReplacement) {
                self->dirtyRegionQueue.erase(
                    std::remove_if(self->dirtyRegionQueue.begin(),
                                   self->dirtyRegionQueue.end(),
                                   [reanalyzeBatchId](const QueuedDirtyRegion &q) {
                                     return q.reanalyzeBatchId == reanalyzeBatchId;
                                   }),
                    self->dirtyRegionQueue.end());
              }
            }
          }
          self->pumpDirtyCaptureRegionQueue();
          if (self->mainComponent && !self->hasQueuedDirtyRegions() &&
              !self->araAnalysisLoading.load(std::memory_order_acquire)) {
            self->mainComponent->hideAnalysisProgress();
          }
        };

        if (!self->araAnalysisController) {
          failAndPump();
          return;
        }

        auto *analyzedProject = self->araAnalysisController->getProject();
        if (!analyzedProject) {
          failAndPump();
          return;
        }

        if (dirtyRegionItem.has_value() && self->multiRegionCapture &&
            !self->multiRegionCapture->isRegionCurrentAndDirty(
                dirtyRegionItem->startSample, dirtyRegionItem->generation)) {
          failAndPump();
          return;
        }

        self->attachMacroParameters(*analyzedProject);

        std::unique_ptr<Project> completedProject;
        const bool hasPreviousCapture =
            previousCapturedProject &&
            previousCapturedProject->getAudioData().waveform.getNumSamples() >
                0;

        if (analyzedProject->isPolyphonic()) {
          completedProject = self->placePolyphonicCapture(
              hasPreviousCapture ? previousCapturedProject.get() : nullptr,
              *analyzedProject, timelineOffsetSeconds);
          if (!completedProject) {
            failAndPump();
            return;
          }
        } else if (hasPreviousCapture) {
          constexpr std::int64_t kMaxAnalysisProjectSamples = 86400000LL;
          completedProject =
              std::make_unique<Project>(*previousCapturedProject);
          auto &dst = completedProject->getAudioData();
          const auto &src = analyzedProject->getAudioData();
          const int dstRate = std::max(1, dst.sampleRate);
          const double sampleOffsetD =
              timelineOffsetSeconds * static_cast<double>(dstRate);
          if (!std::isfinite(timelineOffsetSeconds) ||
              timelineOffsetSeconds < 0.0 || !std::isfinite(sampleOffsetD) ||
              sampleOffsetD > static_cast<double>(kMaxAnalysisProjectSamples)) {
            failAndPump();
            return;
          }
          const std::int64_t sampleOffset64 = std::max<std::int64_t>(
              0, static_cast<std::int64_t>(std::llround(sampleOffsetD)));
          if (sampleOffset64 > kMaxAnalysisProjectSamples ||
              src.waveform.getNumSamples() >
                  kMaxAnalysisProjectSamples - sampleOffset64 ||
              src.originalWaveform.getNumSamples() >
                  kMaxAnalysisProjectSamples - sampleOffset64) {
            failAndPump();
            return;
          }
          const int sampleOffset = static_cast<int>(sampleOffset64);
          const int frameOffset = std::max(
              0, static_cast<int>(std::llround(
                     timelineOffsetSeconds * dstRate /
                     static_cast<double>(HOP_SIZE))));
          const int captureFrames = std::max(
              1, static_cast<int>(std::ceil(
                     src.waveform.getNumSamples() /
                     static_cast<double>(HOP_SIZE))));
          const int captureEndFrame = frameOffset + captureFrames;

          auto mergeBuffer = [sampleOffset](juce::AudioBuffer<float> &to,
                                             const juce::AudioBuffer<float> &from) {
            const int channels =
                std::max(to.getNumChannels(), from.getNumChannels());
            const int required = sampleOffset + from.getNumSamples();
            if (to.getNumChannels() < channels ||
                to.getNumSamples() < required)
              to.setSize(channels, std::max(to.getNumSamples(), required),
                         true, true, false);
            for (int ch = 0; ch < from.getNumChannels(); ++ch)
              to.copyFrom(ch, sampleOffset, from, ch, 0,
                          from.getNumSamples());
          };
          mergeBuffer(dst.waveform, src.waveform);
          mergeBuffer(dst.originalWaveform, src.originalWaveform);

          auto mergeFloats = [frameOffset](std::vector<float> &to,
                                            const std::vector<float> &from) {
            to.resize(std::max(to.size(), static_cast<size_t>(frameOffset) +
                                             from.size()),
                      0.0f);
            std::copy(from.begin(), from.end(), to.begin() + frameOffset);
          };
          auto mergeBools = [frameOffset](std::vector<bool> &to,
                                           const std::vector<bool> &from) {
            to.resize(std::max(to.size(), static_cast<size_t>(frameOffset) +
                                             from.size()),
                      false);
            for (size_t i = 0; i < from.size(); ++i)
              to[static_cast<size_t>(frameOffset) + i] = from[i];
          };
          mergeFloats(dst.rawF0, src.rawF0);
          mergeFloats(dst.cleanedF0, src.cleanedF0);
          mergeFloats(dst.denseF0, src.denseF0);
          mergeFloats(dst.f0, src.f0);
          mergeFloats(dst.baseF0, src.baseF0);
          mergeFloats(dst.basePitch, src.basePitch);
          mergeFloats(dst.deltaPitch, src.deltaPitch);
          mergeBools(dst.voicedMask, src.voicedMask);
          mergeBools(dst.vadMask, src.vadMask);
          dst.breathSibilance.resize(
              std::max(dst.breathSibilance.size(),
                       static_cast<size_t>(frameOffset) +
                           src.breathSibilance.size()),
              0);
          std::copy(src.breathSibilance.begin(), src.breathSibilance.end(),
                    dst.breathSibilance.begin() + frameOffset);
          if (!src.breathGainDb.empty()) {
            dst.breathGainDb.resize(
                std::max(dst.breathGainDb.size(),
                         static_cast<size_t>(frameOffset) +
                             src.breathGainDb.size()),
                0.0f);
            std::copy(src.breathGainDb.begin(), src.breathGainDb.end(),
                      dst.breathGainDb.begin() + frameOffset);
          }
          dst.melSpectrogram.resize(
              std::max(dst.melSpectrogram.size(),
                       static_cast<size_t>(frameOffset) +
                           src.melSpectrogram.size()));
          std::copy(src.melSpectrogram.begin(), src.melSpectrogram.end(),
                    dst.melSpectrogram.begin() + frameOffset);

          auto &notes = completedProject->getNotes();
          notes.erase(
              std::remove_if(notes.begin(), notes.end(),
                             [frameOffset, captureEndFrame](const Note &note) {
                               return note.getSrcStartFrame() < captureEndFrame &&
                                      note.getSrcEndFrame() > frameOffset;
                             }),
              notes.end());
          for (auto note : analyzedProject->getNotes()) {
            note.setStartFrame(note.getStartFrame() + frameOffset);
            note.setEndFrame(note.getEndFrame() + frameOffset);
            note.setSrcStartFrame(note.getSrcStartFrame() + frameOffset);
            note.setSrcEndFrame(note.getSrcEndFrame() + frameOffset);
            note.setRenderedFrames(note.getRenderedStartFrame() + frameOffset,
                                   note.getRenderedEndFrame() + frameOffset);
            completedProject->addNote(std::move(note));
          }

          dst.segmentChunkRanges.erase(
              std::remove_if(dst.segmentChunkRanges.begin(),
                             dst.segmentChunkRanges.end(),
                             [frameOffset, captureEndFrame](const auto &range) {
                               return range.first < captureEndFrame &&
                                      range.second > frameOffset;
                             }),
              dst.segmentChunkRanges.end());
          for (auto range : src.segmentChunkRanges)
            dst.segmentChunkRanges.emplace_back(range.first + frameOffset,
                                                range.second + frameOffset);

          dst.segmentDebugChunks.erase(
              std::remove_if(dst.segmentDebugChunks.begin(),
                             dst.segmentDebugChunks.end(),
                             [frameOffset, captureEndFrame](const auto &chunk) {
                               return chunk.startFrame < captureEndFrame &&
                                      chunk.endFrame > frameOffset;
                             }),
              dst.segmentDebugChunks.end());
          for (auto chunk : src.segmentDebugChunks) {
            chunk.startFrame += frameOffset;
            chunk.endFrame += frameOffset;
            for (auto &event : chunk.events) {
              event.startFrame += frameOffset;
              event.endFrame += frameOffset;
              event.attachedStartFrame += frameOffset;
            }
            dst.segmentDebugChunks.push_back(std::move(chunk));
          }

          dst.timelineOffsetSeconds =
              std::min(std::max(0.0, dst.timelineOffsetSeconds),
                       std::max(0.0, timelineOffsetSeconds));
          auto &sortedNotes = completedProject->getNotes();
          std::sort(sortedNotes.begin(), sortedNotes.end(),
                    [](const Note &a, const Note &b) {
                      if (a.getStartFrame() != b.getStartFrame())
                        return a.getStartFrame() < b.getStartFrame();
                      return a.getEndFrame() < b.getEndFrame();
                    });
        } else {
          completedProject = std::make_unique<Project>(*analyzedProject);
          // The first capture comes back local to zero. Place it at its host
          // position here, not only in the editor: Ableton closes plug-in
          // windows on frozen tracks, so a freeze-captured take finishes
          // analysis headless and was stored, played and persisted from bar 1
          // (issue #19). With the editor attached, its own
          // updateHostAudioTimelineOffset() below now finds the offset already
          // applied and is a no-op.
          if (completedProject->getAudioData().waveform.getNumSamples() > 0 &&
              std::abs(timelineOffsetSeconds -
                       completedProject->getAudioData().timelineOffsetSeconds) >=
                  0.000001 &&
              !repadProjectToTimelineOffset(*completedProject,
                                            timelineOffsetSeconds)) {
            failAndPump();
            return;
          }
          CAPTURE_DIAG("first capture placed at timeline offset " +
                       juce::String(timelineOffsetSeconds, 3) + "s");
        }

        bool staleUnderLock = false;
        {
          const juce::ScopedLock psl(self->processorStateLock);
          if (dirtyRegionItem.has_value() && self->multiRegionCapture &&
              !self->multiRegionCapture->isRegionCurrentAndDirty(
                  dirtyRegionItem->startSample, dirtyRegionItem->generation)) {
            staleUnderLock = true;
          } else {
            if (self->multiRegionCapture &&
                self->multiRegionCapture->getRegionCount() > 0) {
              completedProject->getAudioData().playbackRegionRanges =
                  self->multiRegionCapture->getPlaybackRegionRangesSeconds();
            }
            self->undoManager->clear();
            self->araAnalysisSourceKey = 0;
            self->araAnalysisProjectSnapshot =
                std::make_unique<Project>(*completedProject);
            self->araAnalysisTimelineOffsetSeconds.store(
                completedProject->getAudioData().timelineOffsetSeconds,
                std::memory_order_release);
            self->updateHeadlessAudioSnapshot(
                self->araAnalysisProjectSnapshot.get());
            self->invalidateAraAnalysisProjectJson();
            self->araAnalysisLoading.store(false, std::memory_order_release);
            self->araAnalysisReady.store(self->araAnalysisProjectSnapshot != nullptr,
                                         std::memory_order_release);
            self->startCapturePolyphonicRestore();
            if (dirtyRegionItem.has_value() && self->multiRegionCapture) {
              self->multiRegionCapture->markRegionClean(
                  dirtyRegionItem->startSample, dirtyRegionItem->generation);
            }
            self->syncMultiRegionProcessedAudio(*completedProject);
            {
              const juce::ScopedLock ql(self->captureQueueLock);
              if (shouldReplace && reanalyzeBatchId != 0)
                self->lastCommittedReplaceBatchId = reanalyzeBatchId;
              self->dirtyRegionAnalysisActive = false;
              self->activeDirtyItem.reset();
            }
            if (pendingTakeId != 0) {
              const juce::ScopedLock lock(self->pendingCaptureTakeLock);
              if (self->pendingCaptureTake &&
                  self->pendingCaptureTake->id == pendingTakeId)
                self->pendingCaptureTake.reset();
            }
            CAPTURE_DIAG("capture analysis complete: samples=" +
                         juce::String(completedProject->getAudioData()
                                          .waveform.getNumSamples()) +
                         " notes=" +
                         juce::String((int)completedProject->getNotes().size()) +
                         " editor=" +
                         juce::String((int)(self->mainComponent != nullptr)));

            if (self->mainComponent &&
                self->araAnalysisReady.load(std::memory_order_acquire)) {
              self->mainComponent->restoreProjectSnapshot(
                  *self->araAnalysisProjectSnapshot);
              if (!hasPreviousCapture)
                self->mainComponent->updateHostAudioTimelineOffset(
                    self->araAnalysisTimelineOffsetSeconds.load(
                        std::memory_order_acquire));
              if (auto *positionedProject = self->mainComponent->getProject()) {
                self->araAnalysisProjectSnapshot =
                    std::make_unique<Project>(*positionedProject);
                self->updateHeadlessAudioSnapshot(
                    self->araAnalysisProjectSnapshot.get());
                self->invalidateAraAnalysisProjectJson();
              }
              if (self->araAnalysisProjectSnapshot)
                self->publishPersistentProjectSnapshot(
                    *self->araAnalysisProjectSnapshot);
              self->mainComponent->bindRealtimeProcessor(self->realtimeProcessor);
            } else if (self->araAnalysisProjectSnapshot) {
              self->publishPersistentProjectSnapshot(
                  *self->araAnalysisProjectSnapshot);
              self->bindRealtimeProcessorHeadless();
            }
          }
        }
        if (staleUnderLock) {
          failAndPump();
          return;
        }
        if (self->ipcBridge)
          self->ipcBridge->refreshDescriptorAsync();
        self->publishGhostNoteSummary();
        self->pumpDirtyCaptureRegionQueue();
        if (self->mainComponent && !self->hasQueuedDirtyRegions() &&
            !self->araAnalysisLoading.load(std::memory_order_acquire)) {
          self->mainComponent->hideAnalysisProgress();
        }
      },
      std::move(captureOptions));
}

PitchUndoManager* PitchNetAudioProcessor::getTrackUndoManager(const juce::String& key)
{
  activeUndoTrackKey = key;
  auto& manager = trackUndoManagers[key];
  if (!manager) manager = std::make_unique<PitchUndoManager>(100);
  return manager.get();
}

void PitchNetAudioProcessor::bindAraUndoManager(PitchUndoManager* fallback)
{
  if (!mainComponent) return;
  auto* manager = onAraUndoManagerRequested ? onAraUndoManagerRequested(activeRegionKey) : nullptr;
  mainComponent->bindUndoManager(manager ? manager : fallback);
}

void PitchNetAudioProcessor::setOriginalPlayback(bool enabled) {
  originalPlaybackRequested = enabled;
  nonAraOriginalPlayback.store(enabled);
  refreshOriginalPlayback();
}

void PitchNetAudioProcessor::refreshOriginalPlayback() {
#if JucePlugin_Enable_ARA
  if (araDocumentController != nullptr)
    araDocumentController->setOriginalPlaybackModification(
        originalPlaybackRequested ? activeModification : nullptr);
#endif
}

void PitchNetAudioProcessor::requestPluginProjectRender(
    const Project &projectToRender, PitchNetAudioModification* target,
    bool forceActiveAraRegion) {
  bool renderActiveAraRegion = false;
  EditorController *controller = nullptr;
  Project *backendProject = nullptr;
  juce::Component::SafePointer<juce::Component> safeMain;
  juce::String renderRegionKey;
  std::uint64_t renderRegionRevision = 0;
  PitchNetAudioModification *renderModification = nullptr;
  juce::int64 renderStartSampleInModification = 0;
  double renderRegionStartSeconds = 0.0;
  double renderRegionEndSeconds = 0.0;
  std::vector<juce::Range<int>> renderChangedSampleRanges;
  std::atomic<bool> *pendingRerunPtr = nullptr;
  std::uint64_t renderRestoreGen = 0;

  {
    const juce::ScopedLock psl(processorStateLock);
#if JucePlugin_Enable_ARA
    renderActiveAraRegion =
        target != nullptr ||
        ((canvasShowsActiveAraRegion || forceActiveAraRegion) && activeRegionKey.isNotEmpty());
#else
    juce::ignoreUnused(forceActiveAraRegion);
#endif

    if (renderActiveAraRegion) {
      if (!regionCanvasController)
        regionCanvasController = makeAnalysisController();
    } else if (!araAnalysisController) {
      araAnalysisController = makeAnalysisController();
    }

    controller = renderActiveAraRegion ? regionCanvasController.get()
                                       : araAnalysisController.get();
    juce::String targetKey;
#if JucePlugin_Enable_ARA
    if (target != nullptr) {
      targetKey = pitchnetModificationKey(*target);
      auto &state = modificationRenders.try_emplace(targetKey).first->second;
      if (!state.controller) state.controller = makeAnalysisController();
      controller = state.controller.get();
      pendingRerunPtr = &state.pending;
    }
#endif
    if (controller == nullptr)
      return;

    // A take still being restored has nothing to render with yet: it renders
    // once its masks land (finishPolyphonicAraRestore, or for a captured
    // timeline finishCapturePolyphonicRestore under the empty key).
    if (const auto take = projectToRender.getPolyphonicTake();
        take != nullptr && take->restoring)
      polyphonicRenderAfterRestore.insert(target != nullptr ? targetKey
                                                            : activeRegionKey);

    backendProject = controller->getProject();
    if (!backendProject)
    {
      controller->setProject(std::make_unique<Project>(projectToRender));
      backendProject = controller->getProject();
    }
    else if (backendProject != &projectToRender)
    {
      *backendProject = projectToRender;
    }

    safeMain = juce::Component::SafePointer<juce::Component>(
        mainComponent ? mainComponent->getComponent() : nullptr);

    renderRegionKey = target != nullptr ? targetKey : activeRegionKey;
    if (renderActiveAraRegion) {
      if (const auto it = araRegions.find(renderRegionKey);
          it != araRegions.end())
        renderRegionRevision = it->second.revision;
    }
    renderModification = target != nullptr ? target : activeModification;
    const bool targetIsActiveMod =
        (target == nullptr || target == activeModification);
    renderStartSampleInModification =
        targetIsActiveMod ? activeStartSampleInModification : 0;
    renderRegionStartSeconds =
        targetIsActiveMod ? activeRegionStartSeconds : 0.0;
    renderRegionEndSeconds = targetIsActiveMod
        ? activeRegionEndSeconds
        : projectToRender.getAudioData().waveform.getNumSamples() /
              double(std::max(1, projectToRender.getAudioData().sampleRate));
#if JucePlugin_Enable_ARA
    if (renderActiveAraRegion) {
      const auto &audioData = projectToRender.getAudioData();
      const double renderRate =
          audioData.sampleRate > 0 ? static_cast<double>(audioData.sampleRate)
                                   : getHostSampleRate();
      renderChangedSampleRanges =
          collectDirtyModificationSampleRanges(projectToRender, renderRate);
    }
#endif
    if (pendingRerunPtr == nullptr) {
      pendingRerunPtr = renderActiveAraRegion ? &regionCanvasRenderPendingRerun
                                              : &araRenderPendingRerun;
    }
    renderRestoreGen =
        stateRestoreGeneration.load(std::memory_order_acquire);
  }
  auto &pendingRerun = *pendingRerunPtr;

  controller->resynthesizeIncrementalAsync(
      *backendProject,
      [safeMain](const juce::String &message) {
        juce::MessageManager::callAsync([safeMain, message]() {
          if (auto *view = dynamic_cast<IMainView *>(safeMain.getComponent()))
            view->setStatusMessage(message);
        });
      },
      [gate = lifetimeGate, controller, safeMain, renderActiveAraRegion,
       renderRegionKey, renderRegionRevision, renderModification,
       renderStartSampleInModification, renderRegionStartSeconds,
       renderRegionEndSeconds, renderChangedSampleRanges, target,
       renderRestoreGen](bool success) {
        if (!gate || !gate->alive.load(std::memory_order_acquire))
          return;
        std::unique_lock<std::mutex> execLock(gate->execMutex);
        if (!gate->alive.load(std::memory_order_acquire) ||
            gate->owner == nullptr)
          return;
        auto *self = gate->owner;
        auto clearPendingFlag = [&]() {
          if (target != nullptr) {
            if (auto it = self->modificationRenders.find(renderRegionKey);
                it != self->modificationRenders.end())
              it->second.pending.store(false);
          } else if (renderActiveAraRegion) {
            self->regionCanvasRenderPendingRerun.store(false);
          } else {
            self->araRenderPendingRerun.store(false);
          }
        };
#if JucePlugin_Enable_ARA
        PitchNetAudioModification *modToNotify = nullptr;
        if (renderActiveAraRegion) {
          {
            const juce::ScopedLock psl(self->processorStateLock);
            const auto current = self->araRegions.find(renderRegionKey);
            if (current == self->araRegions.end() ||
                current->second.revision != renderRegionRevision ||
                self->stateRestoreGeneration.load(std::memory_order_acquire) !=
                    renderRestoreGen) {
              clearPendingFlag();
              return; // The host split/replaced this project's note and audio data.
            }

            auto *renderedProject =
                controller != nullptr ? controller->getProject() : nullptr;
            if (success && renderedProject && renderRegionKey.isNotEmpty()) {
              auto *mmRender =
                  juce::MessageManager::getInstanceWithoutCreating();
              const bool onMsgThreadRender =
                  mmRender != nullptr && mmRender->isThisTheMessageThread();
              PitchNetAudioModification *liveMod = nullptr;
              if (onMsgThreadRender && renderModification != nullptr) {
                if (renderModification == self->activeModification) {
                  liveMod = self->activeModification;
                } else if (self->araDocumentController != nullptr) {
                  if (auto *doc = self->araDocumentController->getDocument()) {
                    for (auto *src : doc->getAudioSources<juce::ARAAudioSource>()) {
                      if (src == nullptr)
                        continue;
                      for (auto *mod : src->getAudioModifications()) {
                        if (mod == renderModification) {
                          liveMod = renderModification;
                          break;
                        }
                      }
                      if (liveMod != nullptr)
                        break;
                    }
                  }
                }
              }

              auto *renderSource =
                  liveMod != nullptr ? liveMod->getAudioSource() : nullptr;
              stampSpanInModificationTime(
                  *renderedProject, renderStartSampleInModification,
                  std::max(0.0,
                           renderRegionEndSeconds - renderRegionStartSeconds),
                  renderSource != nullptr ? renderSource->getSampleRate() : 0.0);
              auto &audioData = renderedProject->getAudioData();

              Project *persistentProject = nullptr;
              if (onMsgThreadRender &&
                  renderRegionKey == self->activeRegionKey &&
                  self->canvasShowsActiveAraRegion &&
                  self->mainComponent != nullptr)
                persistentProject = self->mainComponent->getProject();
              if (persistentProject == nullptr)
                persistentProject = current->second.project.get();

              if (persistentProject != nullptr)
                mergeRenderedState(*persistentProject, *renderedProject);
              else
                current->second.project =
                    std::make_unique<Project>(*renderedProject);
              current->second.lastEditEpoch = self->nextAraEditEpoch();
              self->refreshAtomicHasCachedProject();
              if (renderRegionKey == self->activeRegionKey) {
                const Project &snapshotSource =
                    persistentProject != nullptr ? *persistentProject
                                                 : *renderedProject;
                self->araAnalysisProjectSnapshot =
                    std::make_unique<Project>(snapshotSource);
                self->updateHeadlessAudioSnapshot(
                    self->araAnalysisProjectSnapshot.get());
                self->invalidateAraAnalysisProjectJson();
                self->publishPersistentProjectSnapshot(snapshotSource);
              }

              if (liveMod != nullptr) {
                juce::MemoryBlock projectArchive;
                if (self->serializeAraRegionProject(renderRegionKey,
                                                    projectArchive))
                  liveMod->setProjectArchive(projectArchive.getData(),
                                             projectArchive.getSize());

                const auto polyphonicPlayback =
                    renderedProject->isPolyphonic()
                        ? renderedProject->getPolyphonicPlayback()
                        : nullptr;
                const auto &publishedAudio =
                    polyphonicPlayback ? *polyphonicPlayback
                                       : audioData.waveform;
                if (projectHasRegionEdits(*renderedProject) &&
                    publishedAudio.getNumSamples() > 0) {
                  const double processedRate =
                      audioData.sampleRate > 0
                          ? static_cast<double>(audioData.sampleRate)
                          : self->getHostSampleRate();
                  juce::AudioBuffer<float> processedSlice;
                  processedSlice.makeCopyOf(publishedAudio);
                  if (!renderChangedSampleRanges.empty()) {
                    juce::AudioBuffer<float> previousProcessed;
                    double previousRate = 0.0;
                    juce::int64 previousStart = 0;
                    const bool hasPrevious = liveMod->copyProcessedAudio(
                        previousProcessed, previousRate, previousStart);
                    if (hasPrevious)
                      preserveProcessedAudioOutsideRanges(
                          processedSlice, processedRate,
                          /*startSampleInModification*/ 0, previousProcessed,
                          previousRate, previousStart,
                          renderChangedSampleRanges);
                  }
                  ARA_DIAG("publish[render] mod=" + ARA_DIAG_PTR(liveMod) +
                           " key=" + renderRegionKey + " samples=" +
                           juce::String(processedSlice.getNumSamples()) +
                           " rate=" + juce::String(processedRate, 1) +
                           " offset=0" + " fp=" +
                           juce::String(araDiagFingerprint(processedSlice), 6) +
                           " changedRanges=" +
                           juce::String(static_cast<int>(
                               renderChangedSampleRanges.size())));
                  liveMod->setProcessedAudio(processedSlice, processedRate,
                                             /*startSampleInModification*/ 0);
                  modToNotify = liveMod;
                } else if (ARA_DIAG("clear[render] mod=" +
                                    ARA_DIAG_PTR(liveMod) + " key=" +
                                    renderRegionKey),
                           clearProcessedRegionAudio(liveMod)) {
                  modToNotify = liveMod;
                }
              }
            }

            if (target != nullptr)
              ++current->second.revision;
          }

          execLock.unlock();

          if (modToNotify != nullptr) {
            modToNotify->notifyContentChanged(
                juce::ARAContentUpdateScopes::samplesAreAffected(), true);
            for (auto *region : modToNotify->getPlaybackRegions())
              if (region != nullptr)
                region->notifyContentChanged(
                    juce::ARAContentUpdateScopes::samplesAreAffected(), true);
          }

          if (target != nullptr)
            return;
        } else
#endif
        {
          if (success) {
            const juce::ScopedLock psl(self->processorStateLock);
            if (self->stateRestoreGeneration.load(std::memory_order_acquire) !=
                renderRestoreGen) {
              clearPendingFlag();
              return;
            }
            auto *renderedProject =
                controller != nullptr ? controller->getProject() : nullptr;
            if (renderedProject != nullptr) {
              renderedProject->getAudioData().timelineOffsetSeconds =
                  self->araAnalysisTimelineOffsetSeconds.load(
                      std::memory_order_acquire);
              self->araAnalysisProjectSnapshot =
                  std::make_unique<Project>(*renderedProject);
              self->updateHeadlessAudioSnapshot(
                  self->araAnalysisProjectSnapshot.get());
              self->invalidateAraAnalysisProjectJson();
              self->araAnalysisReady.store(true, std::memory_order_release);
              self->publishPersistentProjectSnapshot(*renderedProject);
            }
          }
          if (target != nullptr)
            return;
        }
        juce::MessageManager::callAsync(
            [gate, renderSafeMain = safeMain, success,
             renderActiveAraRegion, renderRegionStartSeconds,
             renderRestoreGen]() {
              juce::ignoreUnused(renderRegionStartSeconds);
              if (!gate || !gate->alive.load(std::memory_order_acquire))
                return;
              std::lock_guard<std::mutex> execLock(gate->execMutex);
              if (!gate->alive.load(std::memory_order_acquire) ||
                  gate->owner == nullptr)
                return;
              auto *self = gate->owner;
              const juce::ScopedLock psl(self->processorStateLock);
              if (self->stateRestoreGeneration.load(
                      std::memory_order_acquire) != renderRestoreGen)
                return;
              if (success && !renderActiveAraRegion &&
                  self->araAnalysisProjectSnapshot) {
                self->syncMultiRegionProcessedAudio(
                    *self->araAnalysisProjectSnapshot);
              }
              if (auto *view =
                      dynamic_cast<IMainView *>(renderSafeMain.getComponent())) {
                if (success) {
                  // updateHostAudioTimelineOffset() REPADS the project's
                  // buffers to relocate content. ARA projects are stored in
                  // modification time and must never be padded: passing the
                  // region's timeline start here re-padded on every render,
                  // and since the stamp resets the field to zero in between,
                  // the waveform grew by the region position each cycle.
                  view->updateHostAudioTimelineOffset(
                      renderActiveAraRegion
                          ? 0.0
                          : self->araAnalysisTimelineOffsetSeconds.load(
                                std::memory_order_acquire));
                  view->bindRealtimeProcessor(self->realtimeProcessor);
                }
                view->finishBackendRender(success);
                view->setStatusMessage({});
              } else if (success && !renderActiveAraRegion &&
                         self->araAnalysisProjectSnapshot) {
                // The render finished after its editor closed. Refresh once on
                // the message thread; bindRealtimeProcessorHeadless() will
                // no-op if a replacement editor has since attached.
                self->bindRealtimeProcessorHeadless();
              }
            });
      },
      pendingRerun, true);
}

void PitchNetAudioProcessor::updateProjectStateFromEditor(
    const Project &project) {
#if JucePlugin_Enable_ARA
  PitchNetAudioModification *modToNotify = nullptr;
#endif
  {
    const juce::ScopedLock psl(processorStateLock);
    pendingEmptyProjectClearGen.store(0, std::memory_order_release);
    ++araCanvasEditSerial;
    std::unique_ptr<Project> araRegionScopedProject;
#if JucePlugin_Enable_ARA
    if (canvasShowsActiveAraRegion && activeRegionKey.isNotEmpty()) {
      araRegionScopedProject = std::make_unique<Project>(project);
      stampActiveRegionSpan(*araRegionScopedProject);

      if (mainComponent != nullptr) {
        if (auto *uiProject = mainComponent->getProject()) {
          stampActiveRegionSpan(*uiProject);
          if (auto *component = mainComponent->getComponent())
            component->repaint();
        }
      }
    }
#endif

    const Project &stateProject =
        araRegionScopedProject != nullptr ? *araRegionScopedProject : project;

    if (&stateProject != araAnalysisProjectSnapshot.get()) {
      araAnalysisProjectSnapshot = std::make_unique<Project>(stateProject);
      updateHeadlessAudioSnapshot(araAnalysisProjectSnapshot.get());
    } else {
      updateHeadlessAudioSnapshot(&stateProject);
    }
    invalidateAraAnalysisProjectJson();
    araAnalysisReady.store(
        stateProject.getAudioData().waveform.getNumSamples() > 0 &&
            (!stateProject.getAudioData().f0.empty() || stateProject.isPolyphonic()),
        std::memory_order_release);
    cachedPitchOffset = stateProject.getGlobalPitchOffset();
    cachedFormantShift = stateProject.getFormantShift();
    publishPersistentProjectSnapshot(stateProject);

#if JucePlugin_Enable_ARA
    if (canvasShowsActiveAraRegion && activeRegionKey.isNotEmpty()) {
      araRegions[activeRegionKey].lastEditEpoch = nextAraEditEpoch();
      if (activeModification != nullptr) {
        juce::MemoryBlock projectArchive;
        if (serializeAraRegionProject(activeRegionKey, projectArchive))
          activeModification->setProjectArchive(projectArchive.getData(),
                                                projectArchive.getSize());
      }

      const auto polyphonicPlayback = stateProject.isPolyphonic()
                                          ? stateProject.getPolyphonicPlayback()
                                          : nullptr;
      static const juce::AudioBuffer<float> noAudio;
      if (activeModification != nullptr && projectHasRegionEdits(stateProject)) {
        const auto &processed =
            isPolyphonicProject(stateProject)
                ? (polyphonicPlayback ? *polyphonicPlayback : noAudio)
                : stateProject.getAudioData().waveform;
        const double processedRate =
            stateProject.getAudioData().sampleRate > 0
                ? static_cast<double>(stateProject.getAudioData().sampleRate)
                : getHostSampleRate();
        if (processed.getNumSamples() > 0) {
          ARA_DIAG("publish[edit] mod=" + ARA_DIAG_PTR(activeModification) +
                   " key=" + activeRegionKey + " samples=" +
                   juce::String(processed.getNumSamples()) + " rate=" +
                   juce::String(processedRate, 1) + " offset=0" +
                   " fp=" + juce::String(araDiagFingerprint(processed), 6));
          activeModification->setProcessedAudio(processed, processedRate,
                                                /*startSampleInModification*/ 0);
          modToNotify = activeModification;
        }
      } else if (activeModification != nullptr) {
        ARA_DIAG("clear[edit] mod=" + ARA_DIAG_PTR(activeModification) +
                 " key=" + activeRegionKey + " reason=noRegionEdits");
        if (clearProcessedRegionAudio(activeModification))
          modToNotify = activeModification;
      }
    }
#endif
    bool skipMultiRegionSync = false;
#if JucePlugin_Enable_ARA
    skipMultiRegionSync =
        canvasShowsActiveAraRegion && activeRegionKey.isNotEmpty();
#endif
    if (!skipMultiRegionSync && multiRegionCapture &&
        multiRegionCapture->getRegionCount() > 0)
      syncMultiRegionProcessedAudio(stateProject);
  }

#if JucePlugin_Enable_ARA
  if (modToNotify != nullptr) {
    modToNotify->notifyContentChanged(
        juce::ARAContentUpdateScopes::samplesAreAffected(), true);
    for (auto *region : modToNotify->getPlaybackRegions())
      if (region != nullptr)
        region->notifyContentChanged(
            juce::ARAContentUpdateScopes::samplesAreAffected(), true);
  }
#endif
  if (ipcBridge)
    ipcBridge->refreshDescriptorAsync();
  publishGhostNoteSummary();
}

#if JucePlugin_Enable_ARA
bool PitchNetAudioProcessor::projectHasRegionEdits(const Project &project) {
  // A polyphonic take: its note edits (no vocal notes, no global offsets).
  if (isPolyphonicProject(project))
    return !project.getPolyphonicEdits().empty();
  if (project.getGlobalPitchOffset() != 0.0f ||
      project.getFormantShift() != 0.0f)
    return true;

  // Compare each note against the original rather than trusting
  // hasRenderedEdit(). That flag is historical: it records that a note once
  // contributed to the persisted composite, and it is only refreshed for
  // commit anchors, so resetting one note cleared its own flag while every
  // other previously-edited note kept the whole region on the resynthesis
  // path. A fully reset region therefore never fell back to the untouched ARA
  // source, and stayed on a re-synthesised blob whose splice boundaries are
  // audible as a click on every syllable.
  //
  // isNeutralForOriginalWaveform() checks timing, pitch, baked delta, offset,
  // formant, volume, tilt, vibrato, drift, smoothing and delta scale, so a
  // note it calls neutral is one the original audio already represents
  // exactly.
  for (const auto &note : project.getNotes())
    if (!note.isRest() && !note.isNeutralForOriginalWaveform())
      return true;

  return false;
}
#endif
const Project *PitchNetAudioProcessor::projectForPersistentState() const {
  if (pendingEmptyProjectClearGen.load(std::memory_order_acquire) != 0)
    return nullptr;

  auto *mm = juce::MessageManager::getInstanceWithoutCreating();
  const bool onMsgThread = mm != nullptr && mm->isThisTheMessageThread();
  if (onMsgThread && mainComponent) {
    if (auto *project = mainComponent->getProject())
      return project;
  }

  if (araAnalysisProjectSnapshot)
    return araAnalysisProjectSnapshot.get();

  if (onMsgThread && araAnalysisController &&
      araAnalysisController->getProject())
    return araAnalysisController->getProject();

  return nullptr;
}

bool PitchNetAudioProcessor::serializePersistentProjectState(
    juce::MemoryBlock &destData, bool hostBackedARA) const {
  destData.setSize(0);
  juce::MemoryOutputStream out(destData, false);
  return serializePersistentProjectState(out, hostBackedARA);
}

bool PitchNetAudioProcessor::serializePersistentProjectState(
    juce::OutputStream &out, bool hostBackedARA) const {
  const auto archiveMode =
      hostBackedARA
          ? ProjectSerializer::BinaryArchiveMode::hostBackedARA
          : ProjectSerializer::BinaryArchiveMode::selfContained;

  if (const auto *project = projectForPersistentState())
    return ProjectSerializer::toBinaryArchive(*project, out, archiveMode);

  // Deliberately outside projectForPersistentState(): there is no Project here
  // to fingerprint, so computePersistentStateKey() returns its "nothing
  // cacheable" sentinel and this path is written fresh every time.
  if (pendingStateJson.isNotEmpty()) {
    Project pendingProject;
    if (ProjectSerializer::fromJson(
            pendingProject, juce::JSON::parse(pendingStateJson)))
      return ProjectSerializer::toBinaryArchive(pendingProject, out,
                                                archiveMode);

    return out.write(pendingStateJson.toRawUTF8(),
                     pendingStateJson.getNumBytesAsUTF8());
  }

  return false;
}

std::uint64_t PitchNetAudioProcessor::computePersistentStateKey(
    const juce::String &parametersXml, bool hostBackedARA) const {
  const Project *project = projectForPersistentState();
  if (project == nullptr)
    return 0;

  std::uint64_t hash = 0xcbf29ce484222325ull;

  const auto hashBytes = [&hash](const void *data, size_t bytes) {
    const auto *cursor = static_cast<const unsigned char *>(data);
    size_t i = 0;
    for (; i + sizeof(std::uint64_t) <= bytes; i += sizeof(std::uint64_t)) {
      std::uint64_t word = 0;
      std::memcpy(&word, cursor + i, sizeof(word));
      hash = (hash ^ word) * 0x100000001b3ull;
    }
    for (; i < bytes; ++i)
      hash = (hash ^ cursor[i]) * 0x100000001b3ull;
  };
  const auto hashValue = [&hash](std::uint64_t value) {
    hash = (hash ^ value) * 0x100000001b3ull;
  };
  const auto hashFloats = [&hashValue,
                           &hashBytes](const std::vector<float> &values) {
    hashValue(values.size());
    if (!values.empty())
      hashBytes(values.data(), values.size() * sizeof(float));
  };
  const auto hashBools = [&hashValue](const std::vector<bool> &values) {
    hashValue(values.size());
    for (bool value : values)
      hashValue(value ? 1u : 0u);
  };

  hashValue(project->uiWidth);
  hashValue(project->uiHeight);
  hashValue(project->thumbnailVisible ? 1u : 0u);
  hashValue(hostBackedARA ? 1u : 0u);
  if (!hostBackedARA && multiRegionCapture)
    hashValue(multiRegionCapture->getContentRevision());
  hashBytes(parametersXml.toRawUTF8(), parametersXml.getNumBytesAsUTF8());

  // Everything the archive's metadata carries - global parameters, note
  // positions, gains, macros, and the modification-time region span - in
  // exactly the shape toBinaryArchive() writes it, so this cannot drift as
  // fields are added.
  const auto metadataJson = juce::JSON::toString(
      ProjectSerializer::toJson(*project, false, false), false);
  hashBytes(metadataJson.toRawUTF8(), metadataJson.getNumBytesAsUTF8());

  // The pitch curves are hashed in full: they are ~1MB for a long take and
  // every edit moves one of them. The waveform buffers are deliberately
  // fingerprinted by shape only. They are tens of MB, originalWaveform never
  // changes after capture, and the rendered waveform cannot change without a
  // resynthesis that moved the curves or metadata hashed above.
  const auto &audioData = project->getAudioData();
  hashValue(static_cast<std::uint64_t>(audioData.sampleRate));
  hashBytes(&audioData.timelineOffsetSeconds,
            sizeof(audioData.timelineOffsetSeconds));
  for (const auto *buffer : {&audioData.waveform, &audioData.originalWaveform}) {
    hashValue(static_cast<std::uint64_t>(buffer->getNumChannels()));
    hashValue(static_cast<std::uint64_t>(buffer->getNumSamples()));
  }

  // A self-contained archive writes every sample of BOTH buffers, so the key
  // has to represent their contents, not just their shape. Shape alone is not
  // enough: an asynchronous resynthesis can land after the edit that triggered
  // it, leaving curves and metadata identical across two saves while the
  // rendered samples differ - the second save would then be handed the first
  // one's blob and persist pre-render audio. Host-backed archives omit both
  // buffers, so they are not scanned there.
  //
  // This is a full memory scan, deliberately. It is still cheaper than the
  // re-archive it avoids, and the alternative - a revision counter bumped at
  // every waveform mutation - would be a correctness invariant that has to be
  // found and maintained at every future write site.
  if (!hostBackedARA) {
    for (const auto *buffer :
         {&audioData.waveform, &audioData.originalWaveform})
      for (int channel = 0; channel < buffer->getNumChannels(); ++channel)
        hashBytes(buffer->getReadPointer(channel),
                  static_cast<size_t>(buffer->getNumSamples()) * sizeof(float));
  }

  hashFloats(audioData.f0);
  hashFloats(audioData.rawF0);
  hashFloats(audioData.cleanedF0);
  hashFloats(audioData.denseF0);
  hashFloats(audioData.baseF0);
  hashFloats(audioData.basePitch);
  hashFloats(audioData.deltaPitch);
  hashBools(audioData.voicedMask);
  hashBools(audioData.vadMask);

  // toBinaryArchive() writes the segment chunks as their own binary section,
  // outside the metadata JSON hashed above, so they need hashing explicitly -
  // otherwise a re-segmentation could be served from the cache as unchanged.
  hashValue(audioData.segmentDebugChunks.size());
  for (const auto &chunk : audioData.segmentDebugChunks) {
    hashValue(static_cast<std::uint64_t>(chunk.chunkIndex));
    hashValue(static_cast<std::uint64_t>(chunk.startFrame));
    hashValue(static_cast<std::uint64_t>(chunk.endFrame));
    hashValue(static_cast<std::uint64_t>(chunk.shortRestThreshold));
    hashValue(chunk.events.size());
    for (const auto &event : chunk.events) {
      hashValue(static_cast<std::uint64_t>(event.startFrame));
      hashValue(static_cast<std::uint64_t>(event.endFrame));
      hashValue(static_cast<std::uint64_t>(event.attachedStartFrame));
      hashBytes(&event.midiNote, sizeof(event.midiNote));
      hashValue(event.isRest ? 1u : 0u);
      hashBytes(&event.durationSeconds, sizeof(event.durationSeconds));
      hashValue(static_cast<std::uint64_t>(event.durationFrames));
    }
  }

  for (const auto &note : project->getNotes()) {
    hashFloats(note.getOriginalDeltaPitch());
    hashFloats(note.getDeltaPitch());
    hashFloats(note.getBakedDeltaPitch());
    hashFloats(note.getF0Values());
  }

  // 0 is the "nothing to cache" sentinel.
  return hash == 0 ? 1 : hash;
}

const juce::String &PitchNetAudioProcessor::getAraAnalysisProjectJson() const {
  if (!araAnalysisProjectJsonValid) {
    araAnalysisProjectJson =
        araAnalysisProjectSnapshot
            ? juce::JSON::toString(
                  ProjectSerializer::toJson(*araAnalysisProjectSnapshot), false)
            : juce::String();
    araAnalysisProjectJsonValid = true;
  }
  return araAnalysisProjectJson;
}

void PitchNetAudioProcessor::invalidateAraAnalysisProjectJson() {
  araAnalysisProjectJson.clear();
  araAnalysisProjectJsonValid = false;
}

void PitchNetAudioProcessor::setAraAnalysisProjectJson(juce::String json) {
  araAnalysisProjectJson = std::move(json);
  araAnalysisProjectJsonValid = true;
}

bool PitchNetAudioProcessor::restoreProjectJsonToProcessorState(
    const juce::String &projectJson) {
  if (projectJson.isEmpty())
    return false;

  auto parsed = juce::JSON::parse(projectJson);
  if (!parsed.isObject())
    return false;

  auto restoredProject = std::make_unique<Project>();
  if (!ProjectSerializer::fromJson(*restoredProject, parsed))
    return false;
  adoptMacroParameters(*restoredProject);
  preparePolyphonicCaptureProject(*restoredProject);

  araAnalysisTimelineOffsetSeconds.store(
      restoredProject->getAudioData().timelineOffsetSeconds,
      std::memory_order_release);
  // The JSON this project was restored from, so
  // there is no need to rebuild it from the
  // snapshot on the next read.
  setAraAnalysisProjectJson(projectJson);
  araAnalysisProjectSnapshot = std::make_unique<Project>(*restoredProject);
  updateHeadlessAudioSnapshot(araAnalysisProjectSnapshot.get());
  araAnalysisLoading.store(false, std::memory_order_release);
  araAnalysisReady.store(
      restoredProject->getAudioData().waveform.getNumSamples() > 0 &&
          (!restoredProject->getAudioData().f0.empty() ||
           restoredProject->isPolyphonic()),
      std::memory_order_release);

  auto *mmJsonRestore = juce::MessageManager::getInstanceWithoutCreating();
  const bool onMsgThreadJsonRestore =
      mmJsonRestore != nullptr && mmJsonRestore->isThisTheMessageThread();
  if (onMsgThreadJsonRestore) {
    if (!araAnalysisController)
      araAnalysisController = makeAnalysisController();
    araAnalysisController->setProject(std::move(restoredProject));
  }
  if (araAnalysisProjectSnapshot)
    publishPersistentProjectSnapshot(*araAnalysisProjectSnapshot);
  startCapturePolyphonicRestore();
  return true;
}

bool PitchNetAudioProcessor::restorePersistentProjectState(
    const void *data, size_t sizeInBytes) {
  if (!data || sizeInBytes == 0)
    return false;

  auto restoredProject = std::make_unique<Project>();
  if (ProjectSerializer::fromBinaryArchive(*restoredProject, data,
                                            sizeInBytes)) {
    adoptMacroParameters(*restoredProject);
    preparePolyphonicCaptureProject(*restoredProject);
    pendingStateJson.clear();
    araAnalysisTimelineOffsetSeconds.store(
        restoredProject->getAudioData().timelineOffsetSeconds,
        std::memory_order_release);
    invalidateAraAnalysisProjectJson();
    araAnalysisProjectSnapshot = std::make_unique<Project>(*restoredProject);
    updateHeadlessAudioSnapshot(araAnalysisProjectSnapshot.get());
    araAnalysisLoading.store(false, std::memory_order_release);
    araAnalysisReady.store(
        restoredProject->getAudioData().waveform.getNumSamples() > 0 &&
            (!restoredProject->getAudioData().f0.empty() ||
             restoredProject->isPolyphonic()),
        std::memory_order_release);
    cachedPitchOffset = restoredProject->getGlobalPitchOffset();
    cachedFormantShift = restoredProject->getFormantShift();

    auto *mm = juce::MessageManager::getInstanceWithoutCreating();
    const bool onMsgThread = mm != nullptr && mm->isThisTheMessageThread();
    if (onMsgThread) {
      if (!araAnalysisController)
        araAnalysisController = makeAnalysisController();
      araAnalysisController->setProject(
          std::make_unique<Project>(*restoredProject));
    }
    publishPersistentProjectSnapshot(*restoredProject);

    if (onMsgThread && mainComponent) {
      mainComponent->restoreProjectSnapshot(*restoredProject);
      mainComponent->bindRealtimeProcessor(realtimeProcessor);
    } else if (!hasEditorOpenAtomic()) {
      bindRealtimeProcessorHeadless();
    }
    if (!onMsgThread && mm != nullptr) {
      const auto restoreGen =
          stateRestoreGeneration.load(std::memory_order_acquire);
      juce::MessageManager::callAsync([gate = lifetimeGate, restoreGen]() {
        if (!gate || !gate->alive.load(std::memory_order_acquire))
          return;
        std::lock_guard<std::mutex> execLock(gate->execMutex);
        if (!gate->alive.load(std::memory_order_acquire) ||
            gate->owner == nullptr)
          return;
        auto *self = gate->owner;
        if (self->stateRestoreGeneration.load(std::memory_order_acquire) !=
            restoreGen)
          return;
        const juce::ScopedLock psl(self->processorStateLock);
        if (!self->araAnalysisController)
          self->araAnalysisController = makeAnalysisController();
        self->araAnalysisController->setProject(
            self->araAnalysisProjectSnapshot
                ? std::make_unique<Project>(*self->araAnalysisProjectSnapshot)
                : nullptr);
        if (self->mainComponent && self->araAnalysisProjectSnapshot) {
          self->mainComponent->restoreProjectSnapshot(
              *self->araAnalysisProjectSnapshot);
          self->mainComponent->bindRealtimeProcessor(self->realtimeProcessor);
        } else if (!self->mainComponent && self->araAnalysisProjectSnapshot) {
          self->bindRealtimeProcessorHeadless();
        }
      });
    }
    startCapturePolyphonicRestore();
#if JucePlugin_Enable_ARA
    if (!isPlaybackRenderer())
#endif
      realtimeProcessor.waitForPendingUpdate();
    if (onMsgThread)
      publishGhostNoteSummary();
    else
      publishGhostNoteSummaryAsync();
    return true;
  }

  juce::String projectJson(
      juce::CharPointer_UTF8(static_cast<const char *>(data)), sizeInBytes);
  if (!restoreProjectJsonToProcessorState(projectJson))
    return false;

  pendingStateJson = projectJson;

  auto *mmJson = juce::MessageManager::getInstanceWithoutCreating();
  const bool onMsgThreadJson = mmJson != nullptr && mmJson->isThisTheMessageThread();
  if (onMsgThreadJson && mainComponent &&
      mainComponent->restoreProjectJson(projectJson)) {
    pendingStateJson.clear();
    if (auto *project = mainComponent->getProject()) {
      preparePolyphonicCaptureProject(*project);
      cachedPitchOffset = project->getGlobalPitchOffset();
      cachedFormantShift = project->getFormantShift();
      araAnalysisProjectSnapshot = std::make_unique<Project>(*project);
      updateHeadlessAudioSnapshot(araAnalysisProjectSnapshot.get());
      invalidateAraAnalysisProjectJson();
      publishPersistentProjectSnapshot(*project);
      startCapturePolyphonicRestore();
    }
    mainComponent->bindRealtimeProcessor(realtimeProcessor);
  } else if (!hasEditorOpenAtomic() && araAnalysisProjectSnapshot) {
    bindRealtimeProcessorHeadless();
  }
  if (!onMsgThreadJson && mmJson != nullptr) {
    const auto restoreGen =
        stateRestoreGeneration.load(std::memory_order_acquire);
    juce::MessageManager::callAsync(
        [gate = lifetimeGate, projectJson, restoreGen]() {
      if (!gate || !gate->alive.load(std::memory_order_acquire))
        return;
      std::lock_guard<std::mutex> execLock(gate->execMutex);
      if (!gate->alive.load(std::memory_order_acquire) ||
          gate->owner == nullptr)
        return;
      auto *self = gate->owner;
      if (self->stateRestoreGeneration.load(std::memory_order_acquire) !=
          restoreGen)
        return;
      const juce::ScopedLock psl(self->processorStateLock);
      if (!self->araAnalysisController)
        self->araAnalysisController = makeAnalysisController();
      if (self->mainComponent &&
          self->mainComponent->restoreProjectJson(projectJson)) {
        self->pendingStateJson.clear();
        if (auto *project = self->mainComponent->getProject()) {
          self->preparePolyphonicCaptureProject(*project);
          self->cachedPitchOffset = project->getGlobalPitchOffset();
          self->cachedFormantShift = project->getFormantShift();
          self->araAnalysisProjectSnapshot = std::make_unique<Project>(*project);
          self->araAnalysisController->setProject(
              std::make_unique<Project>(*project));
          self->updateHeadlessAudioSnapshot(
              self->araAnalysisProjectSnapshot.get());
          self->invalidateAraAnalysisProjectJson();
          self->publishPersistentProjectSnapshot(*project);
          self->startCapturePolyphonicRestore();
        }
        self->mainComponent->bindRealtimeProcessor(self->realtimeProcessor);
      } else {
        self->araAnalysisController->setProject(
            self->araAnalysisProjectSnapshot
                ? std::make_unique<Project>(*self->araAnalysisProjectSnapshot)
                : nullptr);
        if (!self->mainComponent && self->araAnalysisProjectSnapshot)
          self->bindRealtimeProcessorHeadless();
      }
    });
  }

#if JucePlugin_Enable_ARA
  if (!isPlaybackRenderer())
#endif
    realtimeProcessor.waitForPendingUpdate();
  if (onMsgThreadJson)
    publishGhostNoteSummary();
  else
    publishGhostNoteSummaryAsync();

  return true;
}

// ============================================================================
// Editor Connection
// ============================================================================

void PitchNetAudioProcessor::setMainComponent(IMainView *mc) {
  const juce::ScopedLock psl(processorStateLock);
  CAPTURE_DIAG(juce::String(mc ? "editor attached" : "editor detached") +
               " this=" + CAPTURE_DIAG_ID(this) +
               " state=" + captureDiagStateName(multiRegionCapture->getState()) +
               " hasSnapshot=" +
               juce::String((int)(araAnalysisProjectSnapshot != nullptr)));
#if JucePlugin_Enable_ARA
  if (mainComponent != mc) {
    cancelAraTrackAnalysisQueue();
    trackAnalysisCancelled = false;
    trackAnalysisAttempted.clear();
  }
#endif
  if (mainComponent != nullptr && mainComponent != mc) {
    const bool emptyClearPending =
        pendingEmptyProjectClearGen.load(std::memory_order_acquire) != 0;
    if (emptyClearPending) {
      auto displaced = mainComponent->exchangeProject(nullptr);
      juce::ignoreUnused(displaced);
    } else {
      if (auto *project = mainComponent->getProject())
        updateProjectStateFromEditor(*project);
      viewportState = mainComponent->getViewportState();
#if JucePlugin_Enable_ARA
      if (canvasShowsActiveAraRegion && activeRegionKey.isNotEmpty())
        araRegions[activeRegionKey].project =
            mainComponent->exchangeProject(nullptr);
#endif
    }
    mainComponent->bindUndoManager(nullptr);
    mainComponent->bindBackendController(nullptr);
  }

  // A new (or no) canvas starts without the active region's project loaded.
  if (mainComponent != mc)
    canvasShowsActiveAraRegion = false;

  mainComponent = mc;
  atomicHasEditor.store(mc != nullptr, std::memory_order_relaxed);
  if (mc) {
    if (!araAnalysisController)
      araAnalysisController = makeAnalysisController();
    mc->bindBackendController(araAnalysisController.get());
    mc->bindUndoManager(undoManager.get());
    mc->bindRealtimeProcessor(realtimeProcessor);

    bool restoredPersistentProject = false;
#if JucePlugin_Enable_ARA
    if (regionCanvasAnalysisPending.load()) {
      // An ARA host may replace the editor while region analysis is running.
      // Recreate the same empty/modal state in the replacement editor and let
      // subsequent progress callbacks target this current binding.
      auto displaced = mc->exchangeProject(nullptr);
      juce::ignoreUnused(displaced);
      mc->setStatusMessage(TR("progress.analyzing"));
      mc->showAnalysisProgress(0.0);
      restoredPersistentProject = true;
    } else if (activeRegionKey.isNotEmpty()) {
      auto activeIt = araRegions.find(activeRegionKey);
      if (activeIt != araRegions.end() && activeIt->second.project) {
        auto displaced =
            mc->exchangeProject(std::move(activeIt->second.project));
        juce::ignoreUnused(displaced);
        bindAraUndoManager(activeIt->second.ensureUndoManager());
        mc->bindRealtimeProcessor(realtimeProcessor);
        canvasShowsActiveAraRegion = true;
        restoredPersistentProject = true;
      }
    }
#endif
    if (!restoredPersistentProject && pendingStateJson.isNotEmpty() &&
        mc->restoreProjectJson(pendingStateJson)) {
      pendingStateJson.clear();
      restoredPersistentProject = true;
    } else if (!restoredPersistentProject && araAnalysisProjectSnapshot) {
      restoredPersistentProject =
          mc->restoreProjectSnapshot(*araAnalysisProjectSnapshot);
    } else if (!restoredPersistentProject &&
               getAraAnalysisProjectJson().isNotEmpty()) {
      restoredPersistentProject =
          mc->restoreProjectJson(getAraAnalysisProjectJson());
    }

    // Sync current APVTS parameter values to project
    if (auto *project = mc->getProject()) {
      if (restoredPersistentProject)
        adoptMacroParameters(*project);
      else
        attachMacroParameters(*project);
      mc->refreshMidiReference();

      const float po = pitchOffsetParamValue->load();
      const float fs = formantShiftParamValue->load();
      if (std::abs(po) > 0.001f)
        project->setGlobalPitchOffset(po);
      if (std::abs(fs) > 0.001f)
        project->setFormantShift(fs);

      if (restoredPersistentProject) {
        apvts.getParameter(PARAM_PITCH_OFFSET)
            ->setValueNotifyingHost(apvts.getParameter(PARAM_PITCH_OFFSET)
                                       ->convertTo0to1(
                                           project->getGlobalPitchOffset()));
        apvts.getParameter(PARAM_FORMANT_SHIFT)
            ->setValueNotifyingHost(apvts.getParameter(PARAM_FORMANT_SHIFT)
                                       ->convertTo0to1(
                                           project->getFormantShift()));
        araAnalysisProjectSnapshot = std::make_unique<Project>(*project);
        updateHeadlessAudioSnapshot(araAnalysisProjectSnapshot.get());
        invalidateAraAnalysisProjectJson();
        araAnalysisReady.store(
            project->getAudioData().waveform.getNumSamples() > 0 &&
                (!project->getAudioData().f0.empty() || project->isPolyphonic()),
            std::memory_order_release);
        publishPersistentProjectSnapshot(*project);
      }
    }

    mc->restoreViewportState(viewportState);

#if JucePlugin_Enable_ARA
    // The active region is normally set before the editor exists, so every
    // push on that path found mainComponent null and returned without doing
    // anything. Push once here so the ruler lines up with the host timeline
    // as soon as the canvas opens, rather than only after the clip is moved.
    pushTimelineDisplayOffset();
#endif
  } else {
    // Always rebind or clear realtimeProcessor when closing the editor so it
    // can never retain a dangling pointer to mainComponent's destroyed Project.
    bindRealtimeProcessorHeadless();
  }
  refreshAtomicHasCachedProject();
  if (ipcBridge)
    ipcBridge->refreshDescriptorAsync();
}

juce::AudioProcessorEditor *PitchNetAudioProcessor::createEditor() {
  return new PitchNetAudioProcessorEditor(*this);
}

// ============================================================================
// State Save / Load (versioned envelope)
// ============================================================================

void PitchNetAudioProcessor::getStateInformation(
    juce::MemoryBlock &destData) {
  const juce::ScopedLock psl(processorStateLock);
  destData.setSize(0);

  // A take claimed on the audio thread may not have been copied out yet.
  bool adoptedTargeted = false;
  if (adoptFinalizedCaptureTake(&adoptedTargeted)) {
    pendingFinalizeMask.fetch_or(adoptedTargeted ? 1u : 2u,
                                 std::memory_order_acq_rel);
    setCaptureDrainTimerRunning(true);
  }
  std::optional<PendingCaptureTake> pendingTake;
  {
    const juce::ScopedLock lock(pendingCaptureTakeLock);
    pendingTake = pendingCaptureTake;
  }

  auto apvtsState = apvts.copyState();
  auto apvtsXml = apvtsState.createXml();
  const juce::String parametersXml = apvtsXml ? apvtsXml->toString()
                                              : juce::String();

  bool hostBackedARA = false;
#if JucePlugin_Enable_ARA
  // When this processor is attached to an ARA document, the host already owns
  // the immutable source and the ARA object stream persists ProcessedRegionData
  // for edited playback. Keep ordinary/non-ARA plugin state self-contained.
  hostBackedARA = araDocumentController != nullptr &&
                  (activeModification != nullptr || !araRegions.empty() ||
                   !(multiRegionCapture && multiRegionCapture->getRegionCount() > 0));
#endif

  // Hosts ask for plug-in state far more often than the project changes: every
  // project save, every track duplicate, editor close and offline bounce.
  // Re-archiving a multi-minute take each time is what makes saving stall, so
  // hand back the previous blob when nothing moved. The key is a content
  // fingerprint rather than Project::isModified(), which not every edit path
  // sets - a missed invalidation here would silently persist stale audio.
  const auto stateKey = computePersistentStateKey(parametersXml, hostBackedARA);
  if (!pendingTake && stateKey != 0) {
    const juce::ScopedLock sl(stateCacheLock);
    if (stateKey == cachedPluginStateKey &&
        cachedPluginStateBlock.getSize() > 0) {
      destData = cachedPluginStateBlock;
      CAPTURE_DIAG("getStateInformation (cached) bytes=" +
                   juce::String((juce::int64)destData.getSize()) +
                   " state=" + captureDiagStateName(multiRegionCapture->getState()));
      return;
    }
  }

  // Construct the stream only after the cache check. A MemoryOutputStream
  // bound to destData trims that block to the stream's own write size in its
  // destructor, so a stream alive across the cache-hit return above would
  // truncate the copied blob back to zero bytes. The host then saved an empty
  // state (no jucePluginState in the AU ClassInfo) on every save after the
  // first query, and the project reopened with an empty canvas.
  juce::int64 archiveStart = 0;
  juce::int64 archiveEnd = 0;
  juce::int64 preMultiRegionPos = 0;
  bool multiRegionOk = true;
  {
    juce::MemoryOutputStream out(destData, false);

    // Write the archive straight into the host's block and back-patch its length
    // rather than staging it in a second MemoryBlock first, which doubled both
    // the peak footprint and the copying.
    out.writeInt(static_cast<int>(kPluginStateMagic));
    out.writeInt(kPluginStateBinaryVersion);
    writeStateString(out, parametersXml);

    const auto lengthFieldPosition = out.getPosition();
    out.writeInt64(0);
    archiveStart = out.getPosition();
    serializePersistentProjectState(out, hostBackedARA);
    archiveEnd = out.getPosition();

    out.setPosition(lengthFieldPosition);
    out.writeInt64(archiveEnd - archiveStart);
    out.setPosition(archiveEnd);

    if (pendingTake && pendingTake->audio) {
      const auto &audio = *pendingTake->audio;
      out.writeInt(static_cast<int>(kPendingCaptureTakeMagic));
      out.writeInt(kPendingCaptureTakeVersion);
      out.writeDouble(pendingTake->sampleRate);
      out.writeDouble(pendingTake->timelineOffsetSeconds);
      out.writeInt(audio.getNumChannels());
      out.writeInt(audio.getNumSamples());
      for (int ch = 0; ch < audio.getNumChannels(); ++ch)
        out.write(audio.getReadPointer(ch),
                  static_cast<size_t>(audio.getNumSamples()) * sizeof(float));
      CAPTURE_DIAG("getStateInformation: wrote pending take id=" +
                   juce::String((juce::int64)pendingTake->id) +
                   " samples=" + juce::String(audio.getNumSamples()) +
                   " offset=" +
                   juce::String(pendingTake->timelineOffsetSeconds, 3));
    }
    preMultiRegionPos = out.getPosition();
    const bool hasMultiRegions =
        !hostBackedARA && multiRegionCapture &&
        multiRegionCapture->getRegionCount() > 0;
    if (hasMultiRegions)
      multiRegionOk = multiRegionCapture->serializeRegions(out);
    out.flush();
  }

  if (!multiRegionOk) {
    CAPTURE_DIAG("getStateInformation: multiRegionCapture serialization failed; truncating PNMR trailer");
    destData.setSize(static_cast<size_t>(preMultiRegionPos));
  }

  // A blob carrying a pending take or failed trailer write is never reused:
  // the take is dropped from the state as soon as its analysis completes.
  {
    const juce::ScopedLock sl(stateCacheLock);
    cachedPluginStateKey = (pendingTake || !multiRegionOk) ? 0 : stateKey;
    if (pendingTake || !multiRegionOk)
      cachedPluginStateBlock.reset();
    else
      cachedPluginStateBlock = destData;
  }
  CAPTURE_DIAG("getStateInformation bytes=" +
               juce::String((juce::int64)destData.getSize()) +
               " projectBytes=" + juce::String(archiveEnd - archiveStart) +
               " state=" + captureDiagStateName(multiRegionCapture->getState()) +
               " regions=" +
               juce::String(static_cast<int>(multiRegionCapture->getRegionCount())) +
               " analysing=" +
                   juce::String((int)araAnalysisLoading.load(
                       std::memory_order_acquire)));
}

void PitchNetAudioProcessor::setStateInformation(const void *data,
                                                   int sizeInBytes) {
  CAPTURE_DIAG("setStateInformation this=" + CAPTURE_DIAG_ID(this) +
               " bytes=" + juce::String(sizeInBytes) +
               " state=" + captureDiagStateName(multiRegionCapture->getState()) +
               " regions=" +
               juce::String(static_cast<int>(multiRegionCapture->getRegionCount())) +
               " analysing=" +
                   juce::String((int)araAnalysisLoading.load(
                       std::memory_order_acquire)));
  if (!data || sizeInBytes <= 0)
    return;

  const auto clearUndoHistories = [this](bool holdCaptureControlLock = true) {
    // Incoming state replaces whatever this processor held, so the blob
    // cached for the previous project must not outlive it - a later save
    // could otherwise hand the host the state we just replaced.
    stateRestoreGeneration.fetch_add(1, std::memory_order_acq_rel);
    pendingEmptyProjectClearGen.store(0, std::memory_order_release);
    {
      const juce::ScopedLock sl(stateCacheLock);
      cachedPluginStateKey = 0;
      cachedPluginStateBlock.reset();
    }

    const bool wasArmedBeforeClear = isCaptureArmed();
    if (holdCaptureControlLock) {
      const juce::ScopedLock cl(captureControlLock);
      stopCaptureLocked();
    } else {
      stopCaptureLocked();
    }
    undoManager->clear();
    for (auto &[regionKey, regionState] : araRegions) {
      juce::ignoreUnused(regionKey);
      if (regionState.undoManager)
        regionState.undoManager->clear();
    }
    araRegions.clear();
    captureAnalysisJobId.fetch_add(1, std::memory_order_acq_rel);
    {
      const juce::ScopedLock ql(captureQueueLock);
      dirtyRegionQueue.clear();
      dirtyRegionAnalysisActive = false;
      activeDirtyItem.reset();
      lastCommittedReplaceBatchId = 0;
      araAnalysisLoading.store(false, std::memory_order_release);
    }
    araRenderPendingRerun.store(false, std::memory_order_release);
    regionCanvasRenderPendingRerun.store(false, std::memory_order_release);
    for (auto &[modKey, modRender] : modificationRenders) {
      juce::ignoreUnused(modKey);
      modRender.pending.store(false, std::memory_order_release);
    }
    if (araAnalysisController) {
      araAnalysisController->requestCancelLoading();
      if (auto *s = araAnalysisController->getIncrementalSynth())
        s->cancel();
    }
    if (regionCanvasController) {
      regionCanvasController->requestCancelLoading();
      if (auto *s = regionCanvasController->getIncrementalSynth())
        s->cancel();
    }
    for (auto &[modKey, modRender] : modificationRenders) {
      juce::ignoreUnused(modKey);
      if (modRender.controller) {
        modRender.controller->requestCancelLoading();
        if (auto *s = modRender.controller->getIncrementalSynth())
          s->cancel();
      }
    }
    auto *mmClear = juce::MessageManager::getInstanceWithoutCreating();
    const bool onMsgThreadClear =
        mmClear != nullptr && mmClear->isThisTheMessageThread();
    if (onMsgThreadClear) {
      if (araAnalysisController)
        araAnalysisController->setProject(nullptr);
      if (regionCanvasController)
        regionCanvasController->setProject(nullptr);
      for (auto &[modKey, modRender] : modificationRenders) {
        juce::ignoreUnused(modKey);
        if (modRender.controller)
          modRender.controller->setProject(nullptr);
      }
    }
    if (wasArmedBeforeClear) {
      if (onMsgThreadClear) {
        disarmCaptureUi();
      } else {
        pendingDisarmUi.store(true, std::memory_order_release);
        if (mmClear != nullptr)
          captureTakeLauncher.triggerAsyncUpdate();
      }
    }
    if (multiRegionCapture)
      multiRegionCapture->clearAllRegions();
    araAnalysisProjectSnapshot.reset();
    araAnalysisSourceKey = 0;
    araAnalysisReady.store(false, std::memory_order_release);
    araAnalysisTimelineOffsetSeconds.store(0.0, std::memory_order_release);
    pendingStateJson.clear();
    invalidateAraAnalysisProjectJson();
    {
      const juce::ScopedLock lock(pendingCaptureTakeLock);
      pendingCaptureTake.reset();
    }
    updateHeadlessAudioSnapshot(nullptr);
    if (!hasEditorOpenAtomic())
      realtimeProcessor.setProject(nullptr);
#if JucePlugin_Enable_ARA
    activeRegionKey.clear();
  activeRegionSelector.clear();
    activeModification = nullptr;
    refreshOriginalPlayback();
    canvasShowsActiveAraRegion = false;
#endif
    if (auto *mm = juce::MessageManager::getInstanceWithoutCreating();
        mainComponent && mm != nullptr && mm->isThisTheMessageThread())
      mainComponent->bindUndoManager(undoManager.get());
    removeGhostNoteSummary();
    if (ipcBridge)
      ipcBridge->refreshDescriptorAsync();
  };

  {
    juce::MemoryInputStream in(data, static_cast<size_t>(sizeInBytes), false);
    if (static_cast<std::uint32_t>(in.readInt()) == kPluginStateMagic) {
      if (in.readInt() != kPluginStateBinaryVersion)
        return;

      bool restoredMultiRegions = false;
      bool seenMultiRegionTrailer = false;
      bool seenPendingTakeTrailer = false;
      {
        std::unique_lock<std::mutex> execLock;
        if (lifetimeGate)
          execLock = std::unique_lock<std::mutex>(lifetimeGate->execMutex);
        const juce::ScopedLock psl(processorStateLock);
        const juce::ScopedLock cl(captureControlLock);
        clearUndoHistories(/*holdCaptureControlLock=*/false);

        auto parametersXml = readStateString(in);
        if (parametersXml.isNotEmpty()) {
          auto xml = juce::parseXML(parametersXml);
          if (xml) {
            auto tree = juce::ValueTree::fromXml(*xml);
            if (tree.isValid())
              apvts.replaceState(tree);
          }
        }

        bool restoredProjectInState = false;
        const auto projectBytes = in.readInt64();
        CAPTURE_DIAG("setStateInformation: projectBytes=" +
                     juce::String(projectBytes) +
                     (projectBytes > 0 ? " (restoring project)"
                                       : " (no project in state)"));
        if (projectBytes > 0 &&
            projectBytes <= std::numeric_limits<int>::max() &&
            projectBytes <= in.getNumBytesRemaining()) {
          juce::MemoryBlock projectArchive(static_cast<size_t>(projectBytes));
          if (in.read(projectArchive.getData(), static_cast<int>(projectBytes)) ==
              projectBytes) {
            restoredProjectInState = restorePersistentProjectState(
                projectArchive.getData(), projectArchive.getSize());
          }
        }

        // Optional trailers: pending capture take and/or sparse multi-region
        // capture archive. Peek each magic word before dispatching.
        while (in.getNumBytesRemaining() >= 12) {
          const auto trailerPos = in.getPosition();
          const auto magic = static_cast<std::uint32_t>(in.readInt());
          in.setPosition(trailerPos);

          if (magic == kPendingCaptureTakeMagic &&
              in.getNumBytesRemaining() >= 32) {
            if (seenPendingTakeTrailer)
              break;
            in.readInt(); // magic
            if (in.readInt() != kPendingCaptureTakeVersion)
              break;
            const double takeRate = in.readDouble();
            const double takeOffset = in.readDouble();
            const int channels = in.readInt();
            const int samples = in.readInt();
            CAPTURE_DIAG("setStateInformation: pending take in state samples=" +
                         juce::String(samples) + " ch=" + juce::String(channels) +
                         " offset=" + juce::String(takeOffset, 3));
            const bool validHeader =
                std::isfinite(takeRate) && takeRate >= 8000.0 &&
                takeRate <= 384000.0 &&
                std::isfinite(takeOffset) && takeOffset >= 0.0 &&
                takeOffset <= 24.0 * 3600.0 &&
                channels > 0 && channels <= 32 &&
                samples > 0 &&
                samples <= static_cast<int>(std::numeric_limits<int>::max() / sizeof(float));
            if (!validHeader)
              break;
            const auto needed = static_cast<juce::int64>(channels) * samples *
                                static_cast<juce::int64>(sizeof(float));
            if (in.getNumBytesRemaining() >= needed) {
              juce::AudioBuffer<float> audio(channels, samples);
              bool ok = true;
              for (int ch = 0; ch < channels && ok; ++ch) {
                const auto bytes = static_cast<int>(
                    static_cast<size_t>(samples) * sizeof(float));
                ok = in.read(audio.getWritePointer(ch), bytes) == bytes;
              }
              if (ok) {
                storePendingCaptureTake(std::move(audio), takeRate, takeOffset);
                seenPendingTakeTrailer = true;
              } else {
                break;
              }
            } else {
              break;
            }
          } else if (magic == pitchnet::capture::MultiRegionCaptureManager::
                                  kMultiRegionCaptureMagic) {
#if JucePlugin_Enable_ARA
            if (isPlaybackRenderer())
              break;
#endif
            if (seenMultiRegionTrailer || !multiRegionCapture ||
                !multiRegionCapture->deserializeRegions(in))
              break;
            seenMultiRegionTrailer = true;
            multiRegionCapture->publishPlaybackSnapshot(getHostSampleRate());
            restoredMultiRegions = true;
          } else {
            break;
          }
        }

        if (!restoredProjectInState) {
          auto *mmEmpty = juce::MessageManager::getInstanceWithoutCreating();
          const bool onMsgThreadEmpty =
              mmEmpty != nullptr && mmEmpty->isThisTheMessageThread();
          if (onMsgThreadEmpty) {
            if (mainComponent != nullptr) {
              auto displaced = mainComponent->exchangeProject(nullptr);
              juce::ignoreUnused(displaced);
            }
            realtimeProcessor.setProject(nullptr);
            refreshAtomicHasCachedProject();
          } else {
            if (!hasEditorOpenAtomic())
              realtimeProcessor.setProject(nullptr);
            const auto restoreGen =
                stateRestoreGeneration.load(std::memory_order_acquire);
            pendingEmptyProjectClearGen.store(restoreGen,
                                              std::memory_order_release);
            if (!seenPendingTakeTrailer && !restoredMultiRegions &&
                mmEmpty != nullptr) {
              juce::MessageManager::callAsync(
                  [gate = lifetimeGate, restoreGen]() {
                    if (!gate || !gate->alive.load(std::memory_order_acquire))
                      return;
                    std::lock_guard<std::mutex> execLock(gate->execMutex);
                    if (!gate->alive.load(std::memory_order_acquire) ||
                        gate->owner == nullptr)
                      return;
                    auto *self = gate->owner;
                    if (self->stateRestoreGeneration.load(
                            std::memory_order_acquire) != restoreGen)
                      return;
                    const juce::ScopedLock psl(self->processorStateLock);
                    self->pendingEmptyProjectClearGen.store(
                        0, std::memory_order_release);
                    self->araAnalysisProjectSnapshot.reset();
                    if (self->araAnalysisController)
                      self->araAnalysisController->setProject(nullptr);
                    if (self->mainComponent != nullptr) {
                      auto displaced =
                          self->mainComponent->exchangeProject(nullptr);
                      juce::ignoreUnused(displaced);
                    }
                    self->realtimeProcessor.setProject(nullptr);
                    self->refreshAtomicHasCachedProject();
                  });
            }
          }
        }
      }
      if (restoredMultiRegions) {
        if (auto *mm = juce::MessageManager::getInstanceWithoutCreating();
            mm != nullptr && mm->isThisTheMessageThread()) {
          enqueueDirtyCaptureRegions(0.0);
          pumpDirtyCaptureRegionQueue();
        } else if (mm != nullptr) {
          pendingFinalizeMask.fetch_or(1u, std::memory_order_acq_rel);
          setCaptureDrainTimerRunning(true);
          captureTakeLauncher.triggerAsyncUpdate();
        }
      }
      return;
    }
  }

  juce::String rawString(
      juce::CharPointer_UTF8(static_cast<const char *>(data)),
      static_cast<size_t>(sizeInBytes));

  auto parsed = juce::JSON::parse(rawString);
  if (!parsed.isObject())
    return;

  bool notifyLegacyApvts = false;
  float legacyPitchOffset = 0.0f;
  float legacyFormantShift = 0.0f;
  {
    std::unique_lock<std::mutex> jsonExecLock;
    if (lifetimeGate)
      jsonExecLock = std::unique_lock<std::mutex>(lifetimeGate->execMutex);
    const juce::ScopedLock jsonPsl(processorStateLock);
    const juce::ScopedLock jsonCaptureLock(captureControlLock);
    clearUndoHistories(/*holdCaptureControlLock=*/false);

    auto *mmJson = juce::MessageManager::getInstanceWithoutCreating();
    const bool onMsgThread =
        mmJson != nullptr && mmJson->isThisTheMessageThread();
    auto resolveRestoredProject = [&]() -> const Project * {
      const Project *project = nullptr;
      if (onMsgThread && mainComponent != nullptr)
        project = mainComponent->getProject();
      if (project == nullptr)
        project = araAnalysisProjectSnapshot.get();
      if (project == nullptr && onMsgThread && araAnalysisController != nullptr)
        project = araAnalysisController->getProject();
      return project;
    };

    bool restoredJsonProject = false;
    // Check if this is a versioned envelope or legacy project JSON
    if (parsed.hasProperty("pluginStateVersion")) {
      // New versioned format
      // Restore APVTS parameters
      auto parametersXml = parsed.getProperty("parametersXml", "").toString();
      if (parametersXml.isNotEmpty()) {
        auto xml = juce::parseXML(parametersXml);
        if (xml) {
          auto tree = juce::ValueTree::fromXml(*xml);
          if (tree.isValid())
            apvts.replaceState(tree);
        }
      }

      // Restore project state
      auto projectState = parsed.getProperty("projectState", {});
      if (projectState.isObject()) {
        auto projectJson = juce::JSON::toString(projectState, false);
        if (restorePersistentProjectState(projectJson.toRawUTF8(),
                                          projectJson.getNumBytesAsUTF8())) {
          restoredJsonProject = true;
          // Sync project values to cached state
          if (const auto *project = resolveRestoredProject()) {
            cachedPitchOffset = project->getGlobalPitchOffset();
            cachedFormantShift = project->getFormantShift();
          }
        }
      }
    } else {
      // Legacy format: raw project JSON (backward compatibility)
      if (restorePersistentProjectState(rawString.toRawUTF8(),
                                        rawString.getNumBytesAsUTF8())) {
        restoredJsonProject = true;
        // Sync legacy project values to cached state and notify host outside locks
        if (const auto *project = resolveRestoredProject()) {
          legacyPitchOffset = project->getGlobalPitchOffset();
          legacyFormantShift = project->getFormantShift();
          cachedPitchOffset = legacyPitchOffset;
          cachedFormantShift = legacyFormantShift;
          notifyLegacyApvts = true;
        }
      }
    }

    if (!restoredJsonProject) {
      if (onMsgThread) {
        if (mainComponent != nullptr) {
          auto displaced = mainComponent->exchangeProject(nullptr);
          juce::ignoreUnused(displaced);
        }
        realtimeProcessor.setProject(nullptr);
        refreshAtomicHasCachedProject();
      } else {
        if (!hasEditorOpenAtomic())
          realtimeProcessor.setProject(nullptr);
        const auto restoreGen =
            stateRestoreGeneration.load(std::memory_order_acquire);
        pendingEmptyProjectClearGen.store(restoreGen,
                                          std::memory_order_release);
        if (mmJson != nullptr) {
          juce::MessageManager::callAsync([gate = lifetimeGate, restoreGen]() {
            if (!gate || !gate->alive.load(std::memory_order_acquire))
              return;
            std::lock_guard<std::mutex> execLock(gate->execMutex);
            if (!gate->alive.load(std::memory_order_acquire) ||
                gate->owner == nullptr)
              return;
            auto *self = gate->owner;
            if (self->stateRestoreGeneration.load(std::memory_order_acquire) !=
                restoreGen)
              return;
            const juce::ScopedLock psl(self->processorStateLock);
            self->pendingEmptyProjectClearGen.store(
                0, std::memory_order_release);
            self->araAnalysisProjectSnapshot.reset();
            if (self->araAnalysisController)
              self->araAnalysisController->setProject(nullptr);
            if (self->mainComponent != nullptr) {
              auto displaced = self->mainComponent->exchangeProject(nullptr);
              juce::ignoreUnused(displaced);
            }
            self->realtimeProcessor.setProject(nullptr);
            self->refreshAtomicHasCachedProject();
          });
        }
      }
    }
  }

  if (notifyLegacyApvts) {
    if (auto *p = apvts.getParameter(PARAM_PITCH_OFFSET))
      p->setValueNotifyingHost(p->convertTo0to1(legacyPitchOffset));
    if (auto *f = apvts.getParameter(PARAM_FORMANT_SHIFT))
      f->setValueNotifyingHost(f->convertTo0to1(legacyFormantShift));
  }
}

// ============================================================================
// Plugin Filter Factory
// ============================================================================

juce::AudioProcessor *JUCE_CALLTYPE createPluginFilter() {
  return new PitchNetAudioProcessor();
}

#if JucePlugin_Enable_ARA

const ARA::ARAFactory *JUCE_CALLTYPE createARAFactory() {
  return juce::ARADocumentControllerSpecialisation::createARAFactory<
      PitchNetDocumentController>();
}

std::unique_ptr<Project> PitchNetAudioProcessor::copyAraRegionProject(
    const juce::String &key) const {
  if (key == activeRegionKey && canvasShowsActiveAraRegion && mainComponent)
    if (auto *project = mainComponent->getProject())
      return std::make_unique<Project>(*project);
  const auto it = araRegions.find(key);
  return it != araRegions.end() && it->second.project
             ? std::make_unique<Project>(*it->second.project) : nullptr;
}

const Project *PitchNetAudioProcessor::getAraProjectForPreview(
    PitchNetAudioModification *modification, std::uint64_t &revision,
    bool &fromCanvas) {
  revision = 0;
  fromCanvas = false;
  if (modification == nullptr)
    return nullptr;
  const auto modificationKey = pitchnetModificationKey(*modification);
  if (modificationKey == activeRegionKey && canvasShowsActiveAraRegion) {
    fromCanvas = true;
    revision = araCanvasEditSerial;
    return mainComponent != nullptr ? mainComponent->getProject() : nullptr;
  }
  auto it = araRegions.find(modificationKey);
  // Opening the editor does not select/hydrate every modification. Clones
  // and restored inactive regions can therefore have an archive but no entry
  // in this processor's project cache. Read their edit shell without changing
  // selection or launching analysis. Active analysis owns its own completion.
  if ((it == araRegions.end() || !it->second.project) &&
      modificationKey != activeRegionKey) {
    juce::MemoryBlock archive;
    if (modification->copyProjectArchive(archive)) {
      restoreAraRegionProject(modificationKey, archive.getData(), archive.getSize());
      it = araRegions.find(modificationKey);
    }
  }
  if (it == araRegions.end() || !it->second.project)
    return nullptr;

  // Host-backed project archives omit waveforms. The separately saved render
  // supplies the inactive edited waveform without reading the source or
  // computing mel. Normal activation still hydrates originalWaveform/mel.
  auto &audio = it->second.project->getAudioData();
  if (audio.waveform.getNumSamples() == 0) {
    juce::AudioBuffer<float> processed;
    double rate = 0.0;
    juce::int64 start = 0;
    if (modification->copyProcessedAudio(processed, rate, start) && start == 0) {
      const double projectRate = audio.sampleRate > 0 ? audio.sampleRate : rate;
      if (juce::approximatelyEqual(rate, projectRate))
        audio.waveform.makeCopyOf(processed);
      else
        audio.waveform = AudioResampler::resample(processed, rate, projectRate);
      audio.sampleRate = juce::roundToInt(projectRate);
      ++it->second.revision;
    }
  }
  revision = it->second.revision;
  return it->second.project.get();
}

void PitchNetAudioProcessor::installAraRegionProject(
    juce::ARAPlaybackRegion *region, std::unique_ptr<Project> project) {
  const auto key = pitchnetRegionKey(*region);
  if (pendingRegionCanvasAnalysisKey == key) {
    // Host edits can finish while the editor is closed. Installing preserved
    // state must retire a pending job even when no canvas can be attached.
    regionCanvasAnalysisGeneration.fetch_add(1);
    if (regionCanvasController)
      regionCanvasController->requestCancelLoading();
    pendingRegionCanvasAnalysisKey.clear();
    regionCanvasAnalysisPending.store(false);
  }
  auto &state = araRegions[key];
  ++state.revision;
  state.lastEditEpoch = 0;
  // Old undo actions hold pointers to the previous notes and must not survive
  // replacement of that project. The host owns undo of region split/glue.
  state.ensureUndoManager()->clear();
  for (auto& entry : trackUndoManagers) entry.second->removeContext(key);
  if (key == activeRegionKey && mainComponent && canvasShowsActiveAraRegion) {
    auto previous = mainComponent->exchangeProject(nullptr);
    canvasShowsActiveAraRegion = false;
  }
  state.project = std::move(project);
  refreshAtomicHasCachedProject();
  if (key == activeRegionKey) {
    updateActiveAraRegionProperties(region);
    showAraRegionProjectIfActive(key);
  }
  publishGhostNoteSummary();
}

void PitchNetAudioProcessor::setActiveAraRegion(
    juce::ARAPlaybackRegion *region) {
  if (region == nullptr)
    return;

  const auto key = pitchnetRegionKey(*region);
  if (key.isEmpty())
    return;

  const auto selector = pitchnetRegionSelector(*region);

  if (key != activeRegionKey && trackAnalysisRunning) {
    // A host selection can change even while our modal overlay is visible.
    // Retire the old job before selection code assigns a new pending key.
    cancelAraTrackAnalysisQueue();
    trackAnalysisCancelled = false;
    trackAnalysisAttempted.clear();
  }

  if (key == activeRegionKey) {
    // Studio One Event FX can bind and select the playback region before the
    // editor exists. That headless call records activeRegionKey but cannot
    // attach a Project or request region-canvas analysis. When the editor later
    // selects the same region, resume the missing UI initialisation instead of
    // treating the matching key as a completed activation.
    const bool analysisAlreadyPendingForRegion =
        regionCanvasAnalysisPending.load() &&
        pendingRegionCanvasAnalysisKey == key;
    if (mainComponent == nullptr || canvasShowsActiveAraRegion ||
        analysisAlreadyPendingForRegion) {
      // Same modification, so ownership is unchanged and the Project stays
      // bound - but a different window onto it needs its placement refreshed,
      // or the ruler, playhead and stamped span keep describing the sibling
      // that was selected before.
      if (selector != activeRegionSelector) {
        activeRegionSelector = selector;
        updateActiveAraRegionProperties(region);
      }
      bindAraUndoManager(araRegions[key].ensureUndoManager());
      if (ipcBridge)
        ipcBridge->refreshDescriptorAsync();
      return;
    }
  }

  // Return the outgoing region's actual Project to its store. Undo actions
  // retain pointers into this object, so copying a snapshot here would leave
  // that region's history pointing at destroyed notes and F0 arrays.
  if (activeRegionKey.isNotEmpty() && mainComponent != nullptr &&
      canvasShowsActiveAraRegion) {
    auto outgoing = mainComponent->exchangeProject(nullptr);
    if (outgoing) {
      stampActiveRegionSpan(*outgoing);
      setAsidePolyphonicTake(*outgoing);
      araRegions[activeRegionKey].project = std::move(outgoing);
    }
  }

  activeRegionKey = key;
  activeRegionSelector = selector;
  activeModification = region->getAudioModification<PitchNetAudioModification>();
  refreshOriginalPlayback();
  activeRegionStartSeconds = std::max(0.0, region->getStartInPlaybackTime());
  activeRegionEndSeconds = std::max(activeRegionStartSeconds,
                                    region->getEndInPlaybackTime());
  activeStartSampleInModification =
      region->getStartInAudioModificationSamples();

  auto &incomingState = araRegions[key];
  auto *incomingUndoManager = incomingState.ensureUndoManager();
  if (mainComponent != nullptr)
    bindAraUndoManager(incomingUndoManager);

  // Show the incoming region's project. A project analysed in this session is
  // ready immediately. A restored ARA archive has all analysis/edit data but
  // deliberately lacks project waveforms and mel, so it takes the source-read
  // path below to rebuild them without neural analysis.
  if (mainComponent != nullptr) {
    auto it = araRegions.find(key);
    if ((it == araRegions.end() || !it->second.project) &&
        activeModification != nullptr) {
      juce::MemoryBlock archive;
      if (activeModification->copyProjectArchive(archive)) {
        restoreAraRegionProject(key, archive.getData(), archive.getSize());
        // Restoring the archive can synchronously hydrate and move the Project
        // into the canvas. Its map slot is then empty by design, not evidence
        // that anything further needs loading.
        if (canvasShowsActiveAraRegion && mainComponent->getProject() != nullptr)
          return;
        it = araRegions.find(key);
      }
    }
    // The archived-key fallback that stood here loaded state filed under the
    // modification's persistent ID when the live lookup missed. Restored state
    // is now filed under the live key in the first place, so a miss here means
    // there is genuinely nothing to show and analysis should run.

    const bool needsSourceHydration =
        it != araRegions.end() && it->second.project &&
        araRegionProjectNeedsSourceHydration(key);
    if (it != araRegions.end() && it->second.project &&
        !needsSourceHydration) {
      regionCanvasAnalysisGeneration.fetch_add(1);
      if (regionCanvasController)
        regionCanvasController->requestCancelLoading();
      pendingRegionCanvasAnalysisKey.clear();
      regionCanvasAnalysisPending.store(false);
      attachMacroParameters(*it->second.project);
      auto displaced =
          mainComponent->exchangeProject(std::move(it->second.project));
      juce::ignoreUnused(displaced);
      mainComponent->updateHostAudioTimelineOffset(0.0);
      pushTimelineDisplayOffset();
      if (auto *shown = mainComponent->getProject())
        stampActiveRegionSpan(*shown);
      mainComponent->bindRealtimeProcessor(realtimeProcessor);
      canvasShowsActiveAraRegion = true;
      mainComponent->hideAnalysisProgress();
    } else if (araDocumentController != nullptr) {
      // The host selected a region that either has no project yet or has a
      // restored project waiting for its pristine ARA source. Do not expose a
      // partially hydrated project to editing.
      if (mainComponent->getProject() != nullptr) {
        auto displaced = mainComponent->exchangeProject(nullptr);
        juce::ignoreUnused(displaced);
      }
      canvasShowsActiveAraRegion = false;
      pendingRegionCanvasAnalysisKey = key;
      regionCanvasAnalysisPending.store(true);
      mainComponent->setStatusMessage(TR("progress.analyzing"));
      mainComponent->showAnalysisProgress(0.0);
      // requestRegionCanvasAnalysis() hydrates restored state when possible,
      // otherwise it starts analysis. It may have to wait for sample access.
      araDocumentController->requestRegionCanvasAnalysis(region, this);
    }
  }
  if (ipcBridge)
    ipcBridge->refreshDescriptorAsync();
  publishGhostNoteSummary();
}

std::pair<double, double>
PitchNetAudioProcessor::activeRegionSpanInModificationTime() const {
  auto *source = activeModification != nullptr
                     ? activeModification->getAudioSource()
                     : nullptr;
  const double rate = source != nullptr ? source->getSampleRate() : 0.0;
  const double length =
      std::max(0.0, activeRegionEndSeconds - activeRegionStartSeconds);
  if (rate <= 0.0)
    return {0.0, length};
  const double start =
      static_cast<double>(activeStartSampleInModification) / rate;
  return {start, start + length};
}

void PitchNetAudioProcessor::pushTimelineDisplayOffset() const {
  if (mainComponent == nullptr)
    return;

  // regionStartInPlaybackTime - regionStartInModificationTime. Deliberately
  // unclamped: a region windowing the back of a take, placed near the start of
  // the timeline, legitimately yields a negative offset.
  const auto span = activeRegionSpanInModificationTime();
  const double offset =
      activeModification != nullptr ? activeRegionStartSeconds - span.first
                                    : 0.0;
  mainComponent->setTimelineDisplayOffset(offset);
}

void PitchNetAudioProcessor::stampActiveRegionSpan(Project &project) const {
  auto *source = activeModification != nullptr
                     ? activeModification->getAudioSource()
                     : nullptr;
  stampSpanInModificationTime(
      project, activeStartSampleInModification,
      std::max(0.0, activeRegionEndSeconds - activeRegionStartSeconds),
      source != nullptr ? source->getSampleRate() : 0.0);
}

void PitchNetAudioProcessor::updateActiveAraRegionProperties(
    juce::ARAPlaybackRegion *region) {
  if (region == nullptr)
    return;

  const auto key = pitchnetRegionKey(*region);
  const auto newStart = std::max(0.0, region->getStartInPlaybackTime());
  if (key.isEmpty() || key != activeRegionKey)
    return;
  // Siblings share the modification key, so the key alone would let an
  // unselected sibling's move or resize overwrite the selected region's
  // placement - and reselecting the selected region then returns early in
  // setActiveAraRegion(), leaving the ruler and seek mapping on the sibling.
  // Only the selected window updates the placement.
  if (activeRegionSelector.isNotEmpty() &&
      pitchnetRegionSelector(*region) != activeRegionSelector)
    return;

  activeModification = region->getAudioModification<PitchNetAudioModification>();
  refreshOriginalPlayback();
  activeRegionStartSeconds = newStart;
  activeRegionEndSeconds =
      std::max(activeRegionStartSeconds, region->getEndInPlaybackTime());
  activeStartSampleInModification =
      region->getStartInAudioModificationSamples();

  if (mainComponent != nullptr && canvasShowsActiveAraRegion) {
    mainComponent->updateHostAudioTimelineOffset(0.0);
    pushTimelineDisplayOffset();

    if (auto *project = mainComponent->getProject()) {
      stampRegionSpanInModificationTime(*project, region);

      publishPersistentProjectSnapshot(*project);

      if (araAnalysisReady.load(std::memory_order_acquire))
        mainComponent->bindRealtimeProcessor(realtimeProcessor);
    }
  } else if (auto it = araRegions.find(key);
             it != araRegions.end() && it->second.project) {
    stampRegionSpanInModificationTime(*it->second.project, region);
  }
  publishGhostNoteSummaryAsync();
}

bool PitchNetAudioProcessor::isAraCanvasWorkerRunning() const {
  return regionCanvasAnalysisPending.load() && regionCanvasController &&
         regionCanvasController->isLoading();
}

void PitchNetAudioProcessor::cancelAraTrackAnalysisQueue() {
  if (trackAnalysisRunning) {
    regionCanvasAnalysisGeneration.fetch_add(1);
    if (regionCanvasController)
      regionCanvasController->requestCancelLoading();
    pendingRegionCanvasAnalysisKey.clear();
    regionCanvasAnalysisPending.store(false);
    if (mainComponent) {
      mainComponent->hideAnalysisProgress();
    }
  }
  trackAnalysisRunning = false;
  trackAnalysisCancelled = true;
}

void PitchNetAudioProcessor::updateAraTrackAnalysisQueue(
    const std::vector<juce::ARAPlaybackRegion *> &regions) {
  if (!mainComponent || !mainComponent->isTrackViewMode()) {
    cancelAraTrackAnalysisQueue();
    trackAnalysisCancelled = false;
    trackAnalysisAttempted.clear();
    return;
  }
  if (trackAnalysisCancelled || !araDocumentController ||
      araDocumentController->isHostEditing())
    return;

  juce::ARARegionSequence *sequence = nullptr;
  for (auto *region : regions)
    if (region && pitchnetRegionSelector(*region) == activeRegionSelector)
      sequence = region->getRegionSequence();
  if (!sequence) {
    cancelAraTrackAnalysisQueue();
    trackAnalysisCancelled = false;
    return;
  }

  // Resolve only live host objects on each tick. Split/copy siblings share a
  // modification and therefore one analysis, while independent takes do not.
  std::set<juce::String> seen;
  std::vector<juce::ARAPlaybackRegion *> missing;
  for (auto *region : regions) {
    if (!region || region->getRegionSequence() != sequence)
      continue;
    const auto key = pitchnetRegionKey(*region);
    if (!seen.insert(key).second || trackAnalysisAttempted.count(key))
      continue;
    std::uint64_t revision = 0;
    bool fromCanvas = false;
    if (getAraProjectForPreview(
            region->getAudioModification<PitchNetAudioModification>(),
            revision, fromCanvas))
      continue; // Includes restored edit archives: never replace their edits.
    auto *source = region->getAudioModification()->getAudioSource();
    if (!source || !source->isSampleAccessEnabled() || source->getSampleRate() <= 0)
      continue; // Retry when the host makes samples available.
    if (key == activeRegionKey)
      missing.insert(missing.begin(), region);
    else
      missing.push_back(region);
  }

  const bool busy = isAraCanvasWorkerRunning();
  // Rendering uses this controller's Project too. Let existing synthesis and
  // model reloads finish before starting a job that replaces that Project.
  if (!busy && regionCanvasController && regionCanvasController->isInferenceBusy())
    return;
  if (!trackAnalysisRunning && (busy || !missing.empty())) {
    trackAnalysisRunning = true;
    trackAnalysisFinished = 0;
    trackAnalysisFailed = 0;
  }
  if (!trackAnalysisRunning)
    return;
  if (busy) {
    trackAnalysisAttempted.insert(pendingRegionCanvasAnalysisKey);
    missing.erase(std::remove_if(missing.begin(), missing.end(), [this](auto *region) {
      return pitchnetRegionKey(*region) == pendingRegionCanvasAnalysisKey;
    }), missing.end());
  }
  trackAnalysisTotal = trackAnalysisFinished + (busy ? 1 : 0) + (int)missing.size();
  if (!busy && missing.empty()) {
    trackAnalysisRunning = false;
    mainComponent->hideAnalysisProgress();
    if (trackAnalysisFailed > 0)
      mainComponent->setStatusMessage(TR("error.inference_failed") + " (" +
          juce::String(trackAnalysisFailed) + ")");
    return;
  }
  if (busy)
    return;

  auto *next = missing.front();
  trackAnalysisAttempted.insert(pitchnetRegionKey(*next));
  mainComponent->showAnalysisProgress((double)trackAnalysisFinished /
                                      std::max(1, trackAnalysisTotal));
  araDocumentController->requestRegionCanvasAnalysis(next, this);
  if (!isAraCanvasWorkerRunning()) {
    ++trackAnalysisFinished; // A read failure must not stall the entire queue.
    if (!hasAraRegionProject(pitchnetRegionKey(*next))) {
      ++trackAnalysisFailed;
      pendingRegionCanvasAnalysisKey.clear();
      regionCanvasAnalysisPending.store(false);
    }
  }
}

namespace {
// The session's key of a track (region sequence), as the editor's track list
// keys it (araTrackKey in PluginEditor.cpp). Never stored.
juce::String araSequenceKey(const juce::ARARegionSequence *sequence) {
  return juce::String::toHexString(static_cast<juce::int64>(
      reinterpret_cast<std::uintptr_t>(sequence)));
}
} // namespace

juce::ARARegionSequence *PitchNetAudioProcessor::araSequenceFor(
    PitchNetAudioModification *modification) const {
  if (modification == nullptr)
    return nullptr;
  if (araDocumentController != nullptr)
    if (auto *current = araDocumentController->getCurrentPlaybackRegion();
        current != nullptr && current->getAudioModification() == modification)
      return current->getRegionSequence();
  for (auto *region : modification->getPlaybackRegions<juce::ARAPlaybackRegion>())
    if (region != nullptr)
      return region->getRegionSequence();
  return nullptr;
}

std::optional<PitchNetAudioProcessor::AraTrackMode>
PitchNetAudioProcessor::resolveAraTrackMode(juce::ARARegionSequence *sequence) {
  if (sequence == nullptr)
    return std::nullopt;
  const auto key = araSequenceKey(sequence);
  if (const auto it = araTrackModes.find(key); it != araTrackModes.end())
    return it->second;
  // A reopened session: the track's mode is the copy its analysed clips keep.
  for (auto *region : sequence->getPlaybackRegions<juce::ARAPlaybackRegion>()) {
    if (region == nullptr)
      continue;
    const auto *project = findAraRegionProject(pitchnetRegionKey(*region));
    if (project == nullptr)
      continue;
    const auto &state = project->getAnalysisMode();
    if (!state.classified && !state.userChosen)
      continue;
    AraTrackMode mode{state.mode, state.detector, state.userChosen};
    araTrackModes[key] = mode;
    return mode;
  }
  return std::nullopt;
}

void PitchNetAudioProcessor::analyzeAraRegionForCanvas(
    const juce::String &regionKey, PitchNetAudioModification *modification,
    juce::int64 startSampleInModification, double timelineOffsetSeconds,
    const juce::AudioBuffer<float> &buffer, double sampleRate,
    std::shared_ptr<const juce::AudioBuffer<float>> channels) {
  if (regionKey.isEmpty() || buffer.getNumSamples() <= 0 || sampleRate <= 0.0)
    return;

  auto *sequence = araSequenceFor(modification);
  if (const auto trackMode = resolveAraTrackMode(sequence)) {
    startAraRegionAnalysis(regionKey, modification, startSampleInModification,
                           timelineOffsetSeconds, buffer, sampleRate,
                           std::move(channels), *trackMode);
    return;
  }
  if (sequence == nullptr) {
    // Not on a track (yet): its own classification decides.
    startAraRegionAnalysis(regionKey, modification, startSampleInModification,
                           timelineOffsetSeconds, buffer, sampleRate,
                           std::move(channels), std::nullopt);
    return;
  }

  // The track's first analysis: classify every clip on it that has no
  // analysis yet (this one first), and take the duration-weighted majority.
  std::vector<std::pair<juce::AudioBuffer<float>, double>> clips;
  std::vector<juce::String> keys;
  std::vector<double> seconds;
  {
    juce::AudioBuffer<float> own;
    own.makeCopyOf(buffer);
    clips.emplace_back(std::move(own), sampleRate);
    keys.push_back(regionKey);
    seconds.push_back(buffer.getNumSamples() / sampleRate);
  }
  std::set<juce::String> seen{regionKey};
  for (auto *region : sequence->getPlaybackRegions<juce::ARAPlaybackRegion>()) {
    if (region == nullptr)
      continue;
    const auto key = pitchnetRegionKey(*region);
    if (!seen.insert(key).second || findAraRegionProject(key) != nullptr)
      continue;
    auto *source = region->getAudioModification()->getAudioSource();
    if (source == nullptr || !source->isSampleAccessEnabled() ||
        source->getSampleRate() <= 0.0 || source->getSampleCount() <= 0 ||
        source->getSampleCount() > std::numeric_limits<int>::max())
      continue;
    const int numSamples = static_cast<int>(source->getSampleCount());
    juce::AudioBuffer<float> clip(1, numSamples);
    clip.clear();
    juce::ARAAudioSourceReader reader(source);
    if (!reader.read(&clip, 0, numSamples, 0, true, false))
      continue;
    clips.emplace_back(std::move(clip), source->getSampleRate());
    keys.push_back(key);
    seconds.push_back(numSamples / source->getSampleRate());
  }

  if (!regionCanvasController)
    regionCanvasController = makeAnalysisController();
  const auto generation = regionCanvasAnalysisGeneration.fetch_add(1) + 1;
  pendingRegionCanvasAnalysisKey = regionKey;
  regionCanvasAnalysisPending.store(true);
  if (mainComponent) {
    mainComponent->setStatusMessage(TR("progress.analyzing"));
    mainComponent->showAnalysisProgress(trackAnalysisRunning
        ? (double)trackAnalysisFinished / std::max(1, trackAnalysisTotal) : 0.0);
  }

  auto ownBuffer = std::make_shared<juce::AudioBuffer<float>>();
  ownBuffer->makeCopyOf(buffer);
  const auto trackKey = araSequenceKey(sequence);
  regionCanvasController->classifyHostAudioAsync(
      std::move(clips),
      [this, generation, trackKey, keys, seconds, regionKey, modification,
       startSampleInModification, timelineOffsetSeconds, ownBuffer, sampleRate,
       channels](std::vector<AnalysisModeState> states) mutable {
        if (regionCanvasAnalysisGeneration.load() != generation)
          return; // cancelled, or the clip went away
        std::vector<std::pair<AnalysisMode, double>> weights;
        for (size_t i = 0; i < states.size() && i < keys.size(); ++i) {
          if (!states[i].classified)
            continue;
          weights.emplace_back(states[i].detected, seconds[i]);
          araPrepassClassifications[keys[i]] = states[i];
        }
        AraTrackMode trackMode;
        // Nothing classified (no models, all silent): the vocal default.
        trackMode.mode = weights.empty() ? AnalysisMode::Vocal
                                         : analysismode::trackMode(weights);
        araTrackModes.emplace(trackKey, trackMode); // a choice made meanwhile wins
        startAraRegionAnalysis(regionKey, modification, startSampleInModification,
                               timelineOffsetSeconds, *ownBuffer, sampleRate,
                               std::move(channels), araTrackModes[trackKey]);
      });
}

void PitchNetAudioProcessor::discardAraRegionAnalysis(
    const juce::String &regionKey, PitchNetAudioModification *modification) {
  if (pendingRegionCanvasAnalysisKey == regionKey) {
    regionCanvasAnalysisGeneration.fetch_add(1);
    if (regionCanvasController)
      regionCanvasController->requestCancelLoading();
    pendingRegionCanvasAnalysisKey.clear();
    regionCanvasAnalysisPending.store(false);
  }
  if (regionKey == activeRegionKey && canvasShowsActiveAraRegion &&
      mainComponent != nullptr) {
    auto displaced = mainComponent->exchangeProject(nullptr);
    juce::ignoreUnused(displaced);
    canvasShowsActiveAraRegion = false;
  }
  for (auto &entry : trackUndoManagers)
    entry.second->removeContext(regionKey);
  if (const auto it = araRegions.find(regionKey); it != araRegions.end()) {
    if (it->second.undoManager != nullptr)
      it->second.undoManager->clear();
    araRegions.erase(it);
  }
  araPrepassClassifications.erase(regionKey);
  polyphonicRenderAfterRestore.erase(regionKey);
  trackAnalysisAttempted.erase(regionKey);
  if (modification != nullptr) {
    // Its saved analysis must not come back on the next request.
    modification->clearProjectArchive();
    if (clearProcessedRegionAudio(modification)) {
      modification->notifyContentChanged(
          juce::ARAContentUpdateScopes::samplesAreAffected(), true);
      for (auto *region : modification->getPlaybackRegions())
        if (region != nullptr)
          region->notifyContentChanged(
              juce::ARAContentUpdateScopes::samplesAreAffected(), true);
    }
  }
}

void PitchNetAudioProcessor::changeAraTrackAnalysisMode(const AnalysisModeState &next) {
  auto *sequence = araSequenceFor(activeModification);
  if (sequence == nullptr)
    return;
  araTrackModes[araSequenceKey(sequence)] = {next.mode, next.detector, true};

  // Every clip on the track is analysed again in it: the active one now, the
  // others by the track queue or when opened.
  std::set<juce::String> done;
  for (auto *region : sequence->getPlaybackRegions<juce::ARAPlaybackRegion>()) {
    if (region == nullptr)
      continue;
    const auto key = pitchnetRegionKey(*region);
    if (done.insert(key).second)
      discardAraRegionAnalysis(
          key, region->getAudioModification<PitchNetAudioModification>());
  }
  if (araDocumentController == nullptr)
    return;
  auto *current = araDocumentController->getCurrentPlaybackRegion();
  if (current != nullptr && current->getRegionSequence() == sequence)
    araDocumentController->requestRegionCanvasAnalysis(current, this);
}

bool PitchNetAudioProcessor::activeAraTrackHasEdits() {
  auto *sequence = araSequenceFor(activeModification);
  if (sequence == nullptr)
    return false;
  for (auto *region : sequence->getPlaybackRegions<juce::ARAPlaybackRegion>()) {
    if (region == nullptr)
      continue;
    if (const auto *project = findAraRegionProject(pitchnetRegionKey(*region));
        project != nullptr && projectHasRegionEdits(*project))
      return true;
  }
  return false;
}

void PitchNetAudioProcessor::startAraRegionAnalysis(
    const juce::String &regionKey, PitchNetAudioModification *modification,
    juce::int64 startSampleInModification, double timelineOffsetSeconds,
    const juce::AudioBuffer<float> &buffer, double sampleRate,
    std::shared_ptr<const juce::AudioBuffer<float>> channels,
    const std::optional<AraTrackMode> &trackMode) {
  if (regionKey.isEmpty() || buffer.getNumSamples() <= 0 || sampleRate <= 0.0)
    return;

  // The clip is analysed in its track's mode; its own classification (from
  // the track's pre-pass, else made now) stays recorded.
  EditorController::HostAnalysisOptions options;
  options.takeChannels = std::move(channels);
  if (trackMode) {
    options.trackMode = trackMode->mode;
    options.trackDetector = trackMode->detector;
    options.trackModeUserChosen = trackMode->userChosen;
  }
  if (const auto it = araPrepassClassifications.find(regionKey);
      it != araPrepassClassifications.end()) {
    options.initialMode = it->second;
    araPrepassClassifications.erase(it);
  }

  // No audio is published at analysis time (unedited regions play their raw
  // source), but the editable analysis project is cached on the ARA
  // modification so Cubase can archive it using the same object-level model as
  // JUCE's ARAPluginDemo/VocalNet.
  if (!regionCanvasController)
    regionCanvasController = makeAnalysisController();

  const bool backgroundAnalysis = regionKey != activeRegionKey;
  const auto analysisGeneration =
      regionCanvasAnalysisGeneration.fetch_add(1) + 1;
  pendingRegionCanvasAnalysisKey = regionKey;
  regionCanvasAnalysisPending.store(true);

  if (mainComponent) {
    mainComponent->setStatusMessage(TR("progress.analyzing"));
    mainComponent->showAnalysisProgress(trackAnalysisRunning
        ? (double)trackAnalysisFinished / std::max(1, trackAnalysisTotal) : 0.0);
  }

  regionCanvasController->setHostAudioAsync(
      buffer, sampleRate,
      [this, analysisGeneration](double progress, const juce::String &msg) {
        if (regionCanvasAnalysisGeneration.load() != analysisGeneration)
          return;
        juce::MessageManager::callAsync(
            [this, analysisGeneration, progress, msg]() {
              if (regionCanvasAnalysisGeneration.load() !=
                      analysisGeneration ||
                  !regionCanvasAnalysisPending.load() ||
                  mainComponent == nullptr)
                return;

              // Resolve the current editor only after reaching the message
              // thread. The editor that launched this job may have been
              // replaced by the host, but mainComponent now points at the live
              // replacement and cannot be destroyed concurrently here.
              mainComponent->setStatusMessage(msg);
              mainComponent->showAnalysisProgress(trackAnalysisRunning
                  ? (trackAnalysisFinished + progress) / std::max(1, trackAnalysisTotal)
                  : progress);
            });
      },
      [this, regionKey, modification, startSampleInModification,
       analysisGeneration, sampleRate, backgroundAnalysis,
       timelineOffsetSeconds](const juce::AudioBuffer<float> &) {
        if (!regionCanvasController ||
            regionCanvasAnalysisGeneration.load() != analysisGeneration)
          return;
        auto *project = regionCanvasController->getProject();
        if (!project || !projectHasRestorableAnalysisData(*project)) {
          pendingRegionCanvasAnalysisKey.clear();
          regionCanvasAnalysisPending.store(false);
          if (trackAnalysisRunning) {
            ++trackAnalysisFinished;
            ++trackAnalysisFailed;
          }
          else if (mainComponent)
            mainComponent->hideAnalysisProgress();
          return;
        }

        // Analysis is modification-scoped now: the project covers the
        // whole modification and the caller passes zero for the offset.
        juce::ignoreUnused(timelineOffsetSeconds);
        // Length, not absolute end: the span starts at the region's offset
        // into the modification, so pass what remains of the take from there.
        stampSpanInModificationTime(
            *project, startSampleInModification,
            std::max(0.0, project->getAudioData().getDuration() -
                              static_cast<double>(startSampleInModification) /
                                  std::max(1.0, sampleRate)),
            sampleRate);

        attachMacroParameters(*project);

        // Cache this region's analysis so re-selecting it is instant and its
        // edits persist across switches.
        auto &regionState = araRegions[regionKey];
        regionState.project = std::make_unique<Project>(*project);
        regionState.lastEditEpoch = 0;
        refreshAtomicHasCachedProject();
        auto *regionUndoManager = regionState.ensureUndoManager();
        regionUndoManager->clear();
        const bool completedPendingRegion =
            pendingRegionCanvasAnalysisKey == regionKey;

        // State/editor reconstruction can clear activeRegionKey while leaving
        // this exact region analysis pending.  In that case the pending key is
        // still the authoritative selection, so restore its active placement
        // before deciding whether to attach the completed Project.
        if (!backgroundAnalysis && completedPendingRegion && activeRegionKey.isEmpty()) {
          activeRegionKey = regionKey;
          activeModification = modification;
          refreshOriginalPlayback();
          // Placement is the live region's, in host time, exactly as
          // setActiveAraRegion() records it. The analysis offset is always
          // zero and the project spans the whole modification, so neither can
          // stand in for the region's position or length.
          juce::ARAPlaybackRegion *placement = nullptr;
          if (araDocumentController != nullptr) {
            auto *current = araDocumentController->getCurrentPlaybackRegion();
            if (current != nullptr && pitchnetRegionKey(*current) == regionKey)
              placement = current;
          }
          if (placement == nullptr && modification != nullptr) {
            const auto &regions =
                modification->getPlaybackRegions<juce::ARAPlaybackRegion>();
            if (!regions.empty())
              placement = regions.front();
          }
          if (placement != nullptr) {
            activeRegionSelector = pitchnetRegionSelector(*placement);
            activeRegionStartSeconds =
                std::max(0.0, placement->getStartInPlaybackTime());
            activeRegionEndSeconds = std::max(
                activeRegionStartSeconds, placement->getEndInPlaybackTime());
            activeStartSampleInModification =
                placement->getStartInAudioModificationSamples();
          } else {
            activeRegionStartSeconds = 0.0;
            activeRegionEndSeconds = project->getAudioData().getDuration();
            activeStartSampleInModification = startSampleInModification;
          }
        }

        // Paint it onto the canvas if it is still the active region.
        if (regionKey == activeRegionKey && mainComponent) {
          // The canvas is in modification time; the placement is host time.
          const auto latestSpan = activeRegionSpanInModificationTime();
          auto displaced = mainComponent->exchangeProject(
              std::move(araRegions[regionKey].project));
          juce::ignoreUnused(displaced);
          bindAraUndoManager(regionUndoManager);
          // The host may move the region while analysis is running. The
          // analyzed Project is anchored at the position captured at launch;
          // repad every waveform/F0/note array to the latest host position
          // before exposing it, so content and boundary move together.
          mainComponent->updateHostAudioTimelineOffset(0.0);
          pushTimelineDisplayOffset();
          if (auto *positionedProject = mainComponent->getProject())
            stampActiveRegionSpan(*positionedProject);
          mainComponent->bindRealtimeProcessor(realtimeProcessor);
          canvasShowsActiveAraRegion = true;

          // Once the newly analysed project is on the canvas, bring its ARA
          // region into view instead of leaving the viewport at the prior one.
          mainComponent->focusTimelineRange(latestSpan.first, latestSpan.second);

          // exchangeProject() skips the vertical auto-zoom in track view so
          // switching between already-analysed regions keeps the user's zoom.
          // A freshly analysed region has never been framed, so fit it here.
          mainComponent->fitAnalyzedPitchRangeToView();
        }

        if (modification != nullptr) {
          juce::MemoryBlock projectArchive;
          if (serializeAraRegionProject(regionKey, projectArchive))
            modification->setProjectArchive(projectArchive.getData(),
                                            projectArchive.getSize());
        }

        // No audio is published on analysis: an unedited region plays its raw
        // ARA source (VocalNet's model). resynth-on-edit publishes processed
        // audio only for regions the user actually edits — no full re-synthesis
        // of unchanged audio.
        if (completedPendingRegion) {
          pendingRegionCanvasAnalysisKey.clear();
          regionCanvasAnalysisPending.store(false);
        }
        if (trackAnalysisRunning)
          ++trackAnalysisFinished;
        if (mainComponent && !trackAnalysisRunning &&
            (regionKey == activeRegionKey || completedPendingRegion))
          mainComponent->hideAnalysisProgress();
        if (ipcBridge)
          ipcBridge->refreshDescriptorAsync();
        publishGhostNoteSummary();
      },
      std::move(options));
}

void PitchNetAudioProcessor::releaseAraModificationCanvas(
    PitchNetAudioModification *modification) {
  if (modification == nullptr || activeModification != modification)
    return;

  if (mainComponent != nullptr && canvasShowsActiveAraRegion &&
      activeRegionKey.isNotEmpty()) {
    // Deactivation is reversible - redo can reactivate this same object - so
    // the edited project has to survive in the region cache. Discarding it here
    // lost every edit made since the last save whenever a track version was
    // deactivated.
    araRegions[activeRegionKey].project =
        mainComponent->exchangeProject(nullptr);
    mainComponent->bindUndoManager(activeUndoTrackKey.isNotEmpty()
        ? getTrackUndoManager(activeUndoTrackKey) : undoManager.get());
  }

  activeModification = nullptr;
  refreshOriginalPlayback();
  activeRegionKey.clear();
  activeRegionSelector.clear();
  canvasShowsActiveAraRegion = false;
  removeGhostNoteSummary();
  if (ipcBridge)
    ipcBridge->refreshDescriptorAsync();
}

// The host is destroying the selected region. Its selector would outlive it,
// and the sibling guard in updateActiveAraRegionProperties() would then ignore
// every surviving sibling, leaving the ruler, seek mapping and highlighted span
// on the deleted slice. Nothing is selected afterwards, as when a host deletes
// a selected event; the edits stay with the modification.
void PitchNetAudioProcessor::forgetAraPlaybackRegion(
    juce::ARAPlaybackRegion *region) {
  if (region == nullptr || activeRegionSelector.isEmpty() ||
      pitchnetRegionSelector(*region) != activeRegionSelector)
    return;

  releaseAraModificationCanvas(
      region->getAudioModification<PitchNetAudioModification>());
}

void PitchNetAudioProcessor::forgetAraModification(
    PitchNetAudioModification *modification) {
  if (modification == nullptr)
    return;

  releaseAraModificationCanvas(modification);

  // Invalidate pending analysis BEFORE erasing. analyzeAraRegionForCanvas()
  // captures a raw PitchNetAudioModification* in its completion, so a callback
  // landing after this point would otherwise refile state under a dead key or
  // touch a destroyed object. This is the only destruction path, so bumping the
  // generation here is what makes that captured pointer safe: every completion
  // compares the generation before dereferencing.
  if (pendingRegionCanvasAnalysisKey == pitchnetModificationKey(*modification)) {
    regionCanvasAnalysisGeneration.fetch_add(1);
    if (regionCanvasController)
      regionCanvasController->requestCancelLoading();
    pendingRegionCanvasAnalysisKey.clear();
    regionCanvasAnalysisPending.store(false);
  }

  // Edit state is filed under the modification's live key - one entry, not a
  // prefixed family. This previously matched on a "<id>:" prefix left over from
  // the per-region key scheme, which the modification-owned key never matches,
  // so nothing was ever erased and every destroyed modification leaked its
  // Project and undo history. The object is still alive here, so its live key
  // is safe to read.
  const auto key = pitchnetModificationKey(*modification);
  for (auto& entry : trackUndoManagers) entry.second->removeContext(key);
  const auto it = araRegions.find(key);
  if (it != araRegions.end()) {
    if (it->second.undoManager != nullptr)
      it->second.undoManager->clear();
    araRegions.erase(it);
  }
  refreshAtomicHasCachedProject();
  if (ipcBridge)
    ipcBridge->refreshDescriptorAsync();
}

bool PitchNetAudioProcessor::serializeAraRegionProject(
    const juce::String &regionKey, juce::MemoryBlock &out) const {
  out.setSize(0);

  const Project *project = nullptr;
  if (regionKey == activeRegionKey && canvasShowsActiveAraRegion &&
      mainComponent != nullptr)
    project = mainComponent->getProject();
  if (project == nullptr) {
    const auto it = araRegions.find(regionKey);
    if (it != araRegions.end())
      project = it->second.project.get();
  }
  if (project == nullptr)
    return false;

  return ProjectSerializer::toBinaryArchive(
             *project, out,
             ProjectSerializer::BinaryArchiveMode::hostBackedARA) &&
         out.getSize() > 0;
}

bool PitchNetAudioProcessor::hasAraRegionProject(
    const juce::String &regionKey) const {
  if (regionKey == activeRegionKey && canvasShowsActiveAraRegion &&
      mainComponent != nullptr && mainComponent->getProject() != nullptr)
    return true;
  const auto it = araRegions.find(regionKey);
  return it != araRegions.end() && it->second.project != nullptr;
}

bool PitchNetAudioProcessor::araRegionProjectNeedsSourceHydration(
    const juce::String &regionKey) const {
  const Project *project = nullptr;
  if (regionKey == activeRegionKey && canvasShowsActiveAraRegion &&
      mainComponent != nullptr)
    project = mainComponent->getProject();
  if (project == nullptr) {
    const auto it = araRegions.find(regionKey);
    if (it != araRegions.end())
      project = it->second.project.get();
  }

  if (project == nullptr)
    return false;

  return !projectHasSourceData(*project);
}


bool PitchNetAudioProcessor::hydrateAraRegionProject(
    const juce::String &regionKey,
    const juce::AudioBuffer<float> &sourceBuffer,
    double sourceSampleRate,
    std::shared_ptr<const juce::AudioBuffer<float>> channels) {
  if (regionKey.isEmpty() || sourceBuffer.getNumChannels() <= 0 ||
      sourceBuffer.getNumSamples() <= 0 || sourceSampleRate <= 0.0)
    return false;

  Project *project = nullptr;
  if (regionKey == activeRegionKey && canvasShowsActiveAraRegion &&
      mainComponent != nullptr)
    project = mainComponent->getProject();
  if (project == nullptr) {
    const auto it = araRegions.find(regionKey);
    if (it != araRegions.end())
      project = it->second.project.get();
  }
  if (project == nullptr)
    return false;

  if (isPolyphonicProject(*project))
    return hydratePolyphonicAraProject(regionKey, *project, sourceBuffer,
                                       sourceSampleRate, std::move(channels));

  auto &audioData = project->getAudioData();

  // A freshly split clone arrives with everything already populated, so
  // hydration is a no-op for it.
  const bool takesEarlyOut = audioData.waveform.getNumSamples() > 0 &&
                             audioData.originalWaveform.getNumSamples() > 0 &&
                             !audioData.melSpectrogram.empty();
  if (takesEarlyOut) {
    breathsibilance::ensure(audioData);
    return true;
  }

  // Region analysis is stored at PitchNet's working rate, which can differ
  // from the ARA source rate. Recreate the same resampled pristine buffer that
  // EditorController produced during the original analysis.
  const double projectSampleRate =
      audioData.sampleRate > 0 ? static_cast<double>(audioData.sampleRate)
                               : sourceSampleRate;
  juce::AudioBuffer<float> resampledSource;
  const juce::AudioBuffer<float> *hydratedSource = &sourceBuffer;
  if (!juce::approximatelyEqual(projectSampleRate, sourceSampleRate)) {
    resampledSource = AudioResampler::resample(
        sourceBuffer, sourceSampleRate, projectSampleRate);
    if (resampledSource.getNumSamples() <= 0)
      return false;
    hydratedSource = &resampledSource;
  }

  // A timeline-era length check lived here: it compared the end of
  // playbackRegionRanges against the source buffer length, on the assumption
  // that both ran from timeline zero. Ranges are now in modification time and
  // the buffer is always the whole modification, so that comparison only
  // passed when a region happened to end at the end of the take - and sent
  // every other region into a needless full re-analysis, discarding its edits.

  audioData.sampleRate = juce::roundToInt(projectSampleRate);
  if (audioData.originalWaveform.getNumSamples() <= 0)
    audioData.originalWaveform.makeCopyOf(*hydratedSource);

  if (audioData.melSpectrogram.empty()) {
    const auto &sourceWaveform = audioData.originalWaveform;
    MelSpectrogram melComputer(audioData.sampleRate, N_FFT, HOP_SIZE,
                               NUM_MELS, FMIN, FMAX);
    audioData.melSpectrogram = melComputer.compute(
        sourceWaveform.getReadPointer(0), sourceWaveform.getNumSamples());
    if (audioData.melSpectrogram.empty()) {
      ARA_DIAG("hydrateFailed key=" + regionKey + " reason=melComputeFailed");
      return false;
    }
  }

  // Prefer the separately persisted render as the authoritative waveform: it
  // already contains every saved edit, including global processing. Start from
  // the pristine source - the whole modification, in modification time, with no
  // timeline padding - and let the processed audio replace it where present.
  if (audioData.waveform.getNumSamples() <= 0) {
    audioData.waveform.makeCopyOf(*hydratedSource);

    if (regionKey == activeRegionKey && activeModification != nullptr) {
      juce::AudioBuffer<float> processedAudio;
      double processedRate = 0.0;
      juce::int64 processedStartInModification = 0;
      const bool hasProcessedAudio = activeModification->copyProcessedAudio(
          processedAudio, processedRate, processedStartInModification);

      // Processed audio is modification-scoped and stored at offset zero, so
      // it already IS the edited waveform for the whole take. The previous
      // timeline splice rebuilt the buffer starting at the region's offset
      // into the modification, which then got published at offset zero - so
      // every region read its own offset into an already-offset buffer and
      // played the wrong part of the take.
      if (hasProcessedAudio && processedAudio.getNumSamples() > 0) {
        jassert(processedStartInModification == 0);
        if (!juce::approximatelyEqual(processedRate, projectSampleRate)) {
          auto converted = AudioResampler::resample(
              processedAudio, processedRate, projectSampleRate);
          if (converted.getNumSamples() > 0)
            audioData.waveform.makeCopyOf(converted);
        } else {
          audioData.waveform.makeCopyOf(processedAudio);
        }
      }
    }
  }

  // Breath/sibilance labels are not archived; derive them from the source
  // just restored, like the mel spectrogram above.
  breathsibilance::ensure(audioData);

  // Untouched regions and processed renders that no longer cover a
  // trimmed/extended region remain source-backed. There is intentionally no
  // per-note waveform reconstruction path: the composite render is now the
  // sole persisted edited-audio representation.
  if (pendingRegionCanvasAnalysisKey == regionKey) {
    pendingRegionCanvasAnalysisKey.clear();
    regionCanvasAnalysisPending.store(false);
  }
  if (ipcBridge)
    ipcBridge->refreshDescriptorAsync();
  return true;
}

void PitchNetAudioProcessor::setAsidePolyphonicTake(Project &project) {
  // A clip that is not on the canvas keeps its notes, their levels and its
  // edits, but not the analysis (masks, about 20 MB per minute of dense
  // material) or the take's channels and render: shown again, it is hydrated
  // from the host source like a reopened session, and its masks are rebuilt
  // in the background (about 3 s per minute).
  const auto take = project.getPolyphonicTake();
  if (take == nullptr || !take->hasAnalysis() || take->restoring)
    return;
  auto saved = std::make_shared<PolyphonicRestore>();
  saved->params = take->analysis->params;
  saved->notes = take->analysis->notes;
  saved->levels = noteLevels(*take);
  project.setPendingPolyphonicRestore(std::move(saved));
  project.setPolyphonicTake(nullptr);
  project.setPolyphonicPlayback(nullptr);
}

Project *PitchNetAudioProcessor::findAraRegionProject(const juce::String &regionKey) {
  if (regionKey == activeRegionKey && canvasShowsActiveAraRegion &&
      mainComponent != nullptr && mainComponent->getProject() != nullptr)
    return mainComponent->getProject();
  const auto it = araRegions.find(regionKey);
  return it != araRegions.end() ? it->second.project.get() : nullptr;
}

bool PitchNetAudioProcessor::hydratePolyphonicAraProject(
    const juce::String &regionKey, Project &project,
    const juce::AudioBuffer<float> &sourceBuffer, double sourceSampleRate,
    std::shared_ptr<const juce::AudioBuffer<float>> channels) {
  if (projectHasSourceData(project))
    return true;

  // The take's own channels at the project rate, and their mono mix: what the
  // engine analysed (EditorController::analyzePolyphonicTake).
  const auto &input = channels != nullptr && channels->getNumSamples() > 0
                          ? *channels
                          : sourceBuffer;
  const double projectRate = static_cast<double>(SAMPLE_RATE);
  auto source = std::make_shared<juce::AudioBuffer<float>>();
  source->makeCopyOf(input);
  if (source->getNumChannels() > 2)
    source->setSize(2, source->getNumSamples(), true);
  if (!juce::approximatelyEqual(sourceSampleRate, projectRate)) {
    *source = AudioResampler::resample(*source, sourceSampleRate, projectRate);
    if (source->getNumSamples() <= 0)
      return false;
  }
  const auto mixToMono = [](const juce::AudioBuffer<float> &buffer) {
    juce::AudioBuffer<float> mono(1, buffer.getNumSamples());
    mono.clear();
    for (int ch = 0; ch < buffer.getNumChannels(); ++ch)
      mono.addFrom(0, 0, buffer, ch, 0, buffer.getNumSamples(),
                   1.0f / static_cast<float>(buffer.getNumChannels()));
    return mono;
  };

  auto &audioData = project.getAudioData();
  audioData.sampleRate = SAMPLE_RATE;
  if (audioData.originalWaveform.getNumSamples() <= 0)
    audioData.originalWaveform = mixToMono(*source);
  const bool needsWaveform = audioData.waveform.getNumSamples() <= 0;
  if (needsWaveform)
    audioData.waveform.makeCopyOf(audioData.originalWaveform);
  if (needsWaveform || (project.getPolyphonicPlayback() == nullptr &&
                        !project.getPolyphonicEdits().empty())) {
    // The saved render (the edits as last published) is the playback, and
    // its mix what is drawn.
    if (regionKey == activeRegionKey && activeModification != nullptr) {
      juce::AudioBuffer<float> processed;
      double processedRate = 0.0;
      juce::int64 processedStart = 0;
      if (activeModification->copyProcessedAudio(processed, processedRate,
                                                 processedStart) &&
          processed.getNumSamples() > 0 && processedRate > 0.0) {
        if (!juce::approximatelyEqual(processedRate, projectRate))
          processed = AudioResampler::resample(processed, processedRate, projectRate);
        if (processed.getNumSamples() > 0) {
          audioData.waveform = mixToMono(processed);
          project.setPolyphonicPlayback(
              std::make_shared<const juce::AudioBuffer<float>>(std::move(processed)));
        }
      }
    }
  }

  if (project.getPolyphonicTake() == nullptr) {
    const auto pending = project.getPendingPolyphonicRestore();
    if (pending == nullptr)
      return false;
    // Drawn and editable at once from the saved notes; the masks follow in
    // the background.
    project.setPolyphonicTake(makeRestoringTake(
        *pending, audioData.originalWaveform.getNumSamples()));
    if (!polyphonicRestorePool)
      polyphonicRestorePool = std::make_unique<juce::ThreadPool>(1);
    auto cancel = polyphonicRestoreCancel;
    polyphonicRestorePool->addJob([this, regionKey, pending, source, cancel]() {
      auto restored = EditorController::restorePolyphonicTake(
          *pending, std::move(*source), static_cast<double>(SAMPLE_RATE),
          cancel.get());
      if (cancel->load())
        return;
      juce::MessageManager::callAsync([this, regionKey, pending, restored, cancel]() {
        if (!cancel->load())
          finishPolyphonicAraRestore(regionKey, pending, restored);
      });
    });
  }

  if (pendingRegionCanvasAnalysisKey == regionKey) {
    pendingRegionCanvasAnalysisKey.clear();
    regionCanvasAnalysisPending.store(false);
  }
  return true;
}

void PitchNetAudioProcessor::finishPolyphonicAraRestore(
    const juce::String &regionKey, std::shared_ptr<const PolyphonicRestore> pending,
    std::shared_ptr<const PolyphonicTake> restored) {
  auto *project = findAraRegionProject(regionKey);
  // Re-analysed, restored again or gone meanwhile.
  if (project == nullptr || project->getPendingPolyphonicRestore() != pending)
    return;
  if (restored == nullptr) {
    // The take stays drawn from its saved notes and plays its saved render;
    // it renders nothing until analysed again.
    ARA_DIAG("polyphonicRestoreFailed key=" + regionKey);
    polyphonicRenderAfterRestore.erase(regionKey);
    return;
  }
  // Edits made meanwhile (and their undo steps) stay: they live in the project.
  project->setPolyphonicTake(restored);
  project->setPendingPolyphonicRestore(nullptr);
  const bool onCanvas = project == (mainComponent != nullptr ? mainComponent->getProject()
                                                              : nullptr);
  if (onCanvas)
    if (auto *component = mainComponent->getComponent())
      component->repaint();
  if (polyphonicRenderAfterRestore.erase(regionKey) > 0 && onCanvas)
    requestPluginProjectRender(*project);
  if (regionKey == activeRegionKey)
    publishGhostNoteSummary();
}

bool PitchNetAudioProcessor::araRegionProjectAppearsToCover(
    const juce::String &regionKey, double regionStart, double regionEnd) const {
  const Project *project = nullptr;
  if (regionKey == activeRegionKey && canvasShowsActiveAraRegion &&
      mainComponent != nullptr)
    project = mainComponent->getProject();
  if (project == nullptr) {
    const auto it = araRegions.find(regionKey);
    if (it != araRegions.end())
      project = it->second.project.get();
  }
  return project != nullptr &&
         projectAppearsToCoverRegion(*project, regionStart, regionEnd);
}

bool PitchNetAudioProcessor::restoredAraProjectAppearsToCover(
    double regionStart, double regionEnd) const {
  return araAnalysisProjectSnapshot != nullptr &&
         projectAppearsToCoverRegion(*araAnalysisProjectSnapshot, regionStart,
                                     regionEnd);
}

bool PitchNetAudioProcessor::showAraRegionProjectIfActive(
    const juce::String &regionKey) {
  if (regionKey.isEmpty() || regionKey != activeRegionKey ||
      mainComponent == nullptr)
    return false;

  if (canvasShowsActiveAraRegion && mainComponent->getProject() != nullptr)
    return projectHasSourceData(*mainComponent->getProject());

  auto it = araRegions.find(regionKey);
  if (it == araRegions.end() || !it->second.project)
    return false;
  if (araRegionProjectNeedsSourceHydration(regionKey))
    return false;

  regionCanvasAnalysisGeneration.fetch_add(1);
  if (regionCanvasController)
    regionCanvasController->requestCancelLoading();
  if (pendingRegionCanvasAnalysisKey == regionKey)
    pendingRegionCanvasAnalysisKey.clear();
  regionCanvasAnalysisPending.store(false);
  auto *regionUndoManager = it->second.ensureUndoManager();
  attachMacroParameters(*it->second.project);
  auto displaced =
      mainComponent->exchangeProject(std::move(it->second.project));
  juce::ignoreUnused(displaced);
  bindAraUndoManager(regionUndoManager);
  mainComponent->updateHostAudioTimelineOffset(0.0);
  pushTimelineDisplayOffset();
  if (auto *shown = mainComponent->getProject())
    stampActiveRegionSpan(*shown);
  mainComponent->bindRealtimeProcessor(realtimeProcessor);
  canvasShowsActiveAraRegion = true;
  mainComponent->hideAnalysisProgress();
  {
    const auto span = activeRegionSpanInModificationTime();
    mainComponent->focusTimelineRange(span.first, span.second);
  }
  return true;
}

void PitchNetAudioProcessor::restoreAraRegionProject(const juce::String &regionKey,
                                                     const void *data,
                                                     size_t sizeInBytes) {
  ARA_DIAG("restoreProject key=" + regionKey + " bytes=" +
           juce::String((int)sizeInBytes) + " activeKey=" + activeRegionKey);
  if (regionKey.isEmpty() || data == nullptr || sizeInBytes == 0)
    return;

  auto installRestoredProject = [this, &regionKey](
                                    std::unique_ptr<Project> project) {
    if (!macroParameters->midiReference.guide && project->getMidiReference().guide) {
      macroParameters->midiReference = project->getMidiReference();
      if (mainComponent != nullptr)
        mainComponent->refreshMidiReference();
    }
    attachMacroParameters(*project);

    // Restored state is filed under the live key by the document controller, so
    // there is no archived-to-live migration left to do. What stood here
    // matched an incoming archived key against the active region's archived key
    // and moved the Project across; both keys are now the same family.
    //
    // The active region may still have started a fresh analysis before its
    // archive arrived, so that analysis is invalidated below to stop its
    // original notes overwriting the restored edits.
    const juce::String liveKey =
        regionKey == activeRegionKey ? activeRegionKey : juce::String();

    auto &archivedState = araRegions[regionKey];
    archivedState.project = std::move(project);
    archivedState.lastEditEpoch = 0;
    refreshAtomicHasCachedProject();
    archivedState.ensureUndoManager()->clear();
    for (auto& entry : trackUndoManagers) entry.second->removeContext(regionKey);

    if (liveKey.isEmpty())
      return;

    regionCanvasAnalysisGeneration.fetch_add(1);
    if (regionCanvasController)
      regionCanvasController->requestCancelLoading();
    if (pendingRegionCanvasAnalysisKey == liveKey)
      pendingRegionCanvasAnalysisKey.clear();
    regionCanvasAnalysisPending.store(false);

    auto &liveState = araRegions[liveKey];
    auto *liveUndoManager = liveState.ensureUndoManager();
    liveUndoManager->clear();

    if (mainComponent == nullptr || liveKey != activeRegionKey)
      return;

    if (liveState.project != nullptr &&
        !projectHasSourceData(*liveState.project)) {
      // Keep the restored analysis shell out of the editor until its immutable
      // source, source-derived mel, and rendered waveform have been rebuilt.
      // Otherwise an edit could synthesize without all required inputs.
      if (mainComponent->getProject() != nullptr) {
        auto displaced = mainComponent->exchangeProject(nullptr);
        juce::ignoreUnused(displaced);
      }
      bindAraUndoManager(liveUndoManager);
      canvasShowsActiveAraRegion = false;
      pendingRegionCanvasAnalysisKey.clear();
      regionCanvasAnalysisPending.store(false);
      mainComponent->setStatusMessage(TR("progress.analyzing"));
      mainComponent->showAnalysisProgress(0.0);

      if (araDocumentController != nullptr && activeModification != nullptr) {
        for (auto *region : activeModification->getPlaybackRegions<
                 juce::ARAPlaybackRegion>()) {
          if (region == nullptr || pitchnetRegionKey(*region) != liveKey)
            continue;
          pendingRegionCanvasAnalysisKey = liveKey;
          regionCanvasAnalysisPending.store(true);
          araDocumentController->setCurrentPlaybackRegion(region);
          araDocumentController->requestRegionCanvasAnalysis(region, this);
          break;
        }
      }
      if (ipcBridge)
        ipcBridge->refreshDescriptorAsync();
      publishGhostNoteSummary();
      return;
    }

    auto displaced =
        mainComponent->exchangeProject(std::move(liveState.project));
    juce::ignoreUnused(displaced);
    bindAraUndoManager(liveUndoManager);
    mainComponent->updateHostAudioTimelineOffset(0.0);
    pushTimelineDisplayOffset();
    if (auto *shown = mainComponent->getProject())
      stampActiveRegionSpan(*shown);
    mainComponent->bindRealtimeProcessor(realtimeProcessor);
    canvasShowsActiveAraRegion = true;
    mainComponent->hideAnalysisProgress();
    {
      const auto span = activeRegionSpanInModificationTime();
      mainComponent->focusTimelineRange(span.first, span.second);
    }
    if (ipcBridge)
      ipcBridge->refreshDescriptorAsync();
    publishGhostNoteSummary();
  };

  auto project = std::make_unique<Project>();
  if (ProjectSerializer::fromBinaryArchive(*project, data, sizeInBytes) &&
      projectHasRestorableAnalysisData(*project)) {
    installRestoredProject(std::move(project));
    return;
  }

  const juce::String json(juce::CharPointer_UTF8(static_cast<const char *>(data)),
                          sizeInBytes);
  const auto parsed = juce::JSON::parse(json);
  if (!parsed.isObject())
    return;

  project = std::make_unique<Project>();
  if (ProjectSerializer::fromJson(*project, parsed) &&
      projectHasRestorableAnalysisData(*project))
    installRestoredProject(std::move(project));
}

void PitchNetAudioProcessor::attachMacroParameters(Project &project) {
  if (!macroParameters->projectKeyInitialized && project.getMacroParameters()->projectKeyInitialized) {
    macroParameters->projectKeyRoot = project.getProjectKeyRoot();
    macroParameters->projectKeyMode = project.getProjectKeyMode();
    macroParameters->projectKeyInitialized = true;
  }
  project.setMacroParameters(macroParameters);
}

void PitchNetAudioProcessor::adoptMacroParameters(Project &project) {
  if (const auto restored = project.getMacroParameters())
    *macroParameters = *restored;
  project.setMacroParameters(macroParameters);
}

void PitchNetAudioProcessor::refreshIpcDescriptorAsync() {
  if (ipcBridge)
    ipcBridge->refreshDescriptorAsync();
}

std::set<juce::String>
PitchNetAudioProcessor::getSelectedReferenceTrackIds() const {
  return selectedReferenceTrackIds;
}

void PitchNetAudioProcessor::setReferenceTrackSettings(
    std::set<juce::String> selectedIds, bool showIntervalBadges) {
  selectedReferenceTrackIds = std::move(selectedIds);
  showGhostIntervalBadges = showIntervalBadges;
}

void PitchNetAudioProcessor::removeGhostNoteSummary() {
  pitchnet::ghost::SharedNoteSummaryBus::getInstance().removeInstance(
      instanceUuid);
}

void PitchNetAudioProcessor::publishGhostNoteSummaryAsync() {
  std::shared_ptr<GhostPublishTarget> target;
  {
    const juce::SpinLock::ScopedLockType lock(hostTrackNameLock);
    target = ghostPublishTarget;
  }
  if (!target || !target->alive.load(std::memory_order_acquire))
    return;
  if (target->pending.exchange(true, std::memory_order_acq_rel))
    return;
  auto *mm = juce::MessageManager::getInstanceWithoutCreating();
  if (mm == nullptr) {
    target->pending.store(false, std::memory_order_release);
    return;
  }
  bool dispatched = false;
  try {
    dispatched = juce::MessageManager::callAsync([target]() {
      std::lock_guard<std::mutex> execLock(target->execMutex);
      target->pending.store(false, std::memory_order_release);
      if (!target->alive.load(std::memory_order_acquire) ||
          target->owner == nullptr)
        return;
      target->owner->publishGhostNoteSummary();
    });
  } catch (...) {
    dispatched = false;
  }
  if (!dispatched)
    target->pending.store(false, std::memory_order_release);
}

void PitchNetAudioProcessor::publishGhostNoteSummary() {
  if (!ghostPublishTarget ||
      !ghostPublishTarget->alive.load(std::memory_order_acquire))
    return;

#if JucePlugin_Enable_ARA
  const bool isStub =
      isBoundToARA() && isPlaybackRenderer() && !isEditorRenderer() &&
      !isEditorView() && !hasEditorOpenAtomic() && !hasHydratedProjectAtomic();
  if (isStub) {
    removeGhostNoteSummary();
    return;
  }
#endif

  const Project *project = nullptr;
  double timelineOffsetSeconds = 0.0;
  std::optional<std::pair<double, double>> clipHostSpan;
#if JucePlugin_Enable_ARA
  const bool nonRegionFallback =
      mainComponent != nullptr && mainComponent->getProject() != nullptr &&
      !canvasShowsActiveAraRegion;
#endif

  if (mainComponent != nullptr && mainComponent->getProject() != nullptr) {
    project = mainComponent->getProject();
#if JucePlugin_Enable_ARA
    if (!nonRegionFallback && activeRegionKey.isNotEmpty() &&
        araRegionProjectNeedsSourceHydration(activeRegionKey)) {
      project = nullptr;
    }
#endif
  }
#if JucePlugin_Enable_ARA
  else if ((araDocumentController != nullptr || activeRegionKey.isNotEmpty()) &&
           (activeRegionKey.isNotEmpty() || !araRegions.empty() ||
            !(multiRegionCapture && multiRegionCapture->getRegionCount() > 0))) {
    if (!regionCanvasAnalysisPending.load() && activeRegionKey.isNotEmpty() &&
        !araRegionProjectNeedsSourceHydration(activeRegionKey)) {
      if (const auto it = araRegions.find(activeRegionKey);
          it != araRegions.end() && it->second.project != nullptr)
        project = it->second.project.get();
    }
  }
#endif
  else {
    project = araAnalysisProjectSnapshot.get();
  }

  if (project == nullptr) {
    removeGhostNoteSummary();
    return;
  }

  const auto &audio = project->getAudioData();
  const bool hydrated =
      (project->isPolyphonic() || project->getPendingPolyphonicRestore() != nullptr)
          ? (project->getPolyphonicTake() != nullptr &&
             audio.waveform.getNumSamples() > 0 &&
             audio.originalWaveform.getNumSamples() > 0)
          : (audio.getNumFrames() > 0 &&
             audio.waveform.getNumSamples() > 0 &&
             audio.originalWaveform.getNumSamples() > 0);
  if (!hydrated) {
    removeGhostNoteSummary();
    return;
  }

#if JucePlugin_Enable_ARA
  if (!nonRegionFallback && activeModification != nullptr) {
    const auto span = activeRegionSpanInModificationTime();
    timelineOffsetSeconds = activeRegionStartSeconds - span.first;
    if (activeRegionEndSeconds > activeRegionStartSeconds)
      clipHostSpan = {activeRegionStartSeconds, activeRegionEndSeconds};
  }
#endif

  juce::String trackName;
  std::optional<juce::Colour> trackColour;
  {
    const juce::SpinLock::ScopedLockType lock(hostTrackNameLock);
    trackName = hostTrackName;
    trackColour = hostTrackColour;
  }
  if (trackName.isEmpty())
    trackName = project->getName().isNotEmpty() ? project->getName() : "PitchNet";

  auto snapshot = pitchnet::ghost::buildTrackSnapshotFromProject(
      *project, instanceUuid, trackName, timelineOffsetSeconds, trackColour, false,
      clipHostSpan);
  pitchnet::ghost::SharedNoteSummaryBus::getInstance().publishSnapshot(
      std::move(snapshot));
}

void PitchNetAudioProcessor::detachAraDocumentController(
    PitchNetDocumentController *dc) noexcept {
  std::lock_guard<std::recursive_mutex> lk(araRegistration->lifecycleMutex);
  if (araDocumentController == dc)
    araDocumentController = nullptr;
}

void PitchNetAudioProcessor::setAraDocumentController(
    PitchNetDocumentController *dc) {
  std::shared_ptr<AraControllerLifetime> oldCtrl;
  const auto newCtrl = dc != nullptr ? dc->getControllerLifetime() : nullptr;
  {
    std::lock_guard<std::recursive_mutex> lk(araRegistration->lifecycleMutex);
    if (araDocumentController != dc) {
      oldCtrl = araRegistration->boundController;
      araRegistration->boundController = newCtrl;
      araDocumentController = dc;
    }
  }

  if (oldCtrl && oldCtrl != newCtrl) {
    std::lock_guard<std::mutex> ctrlLock(oldCtrl->mutex);
    if (oldCtrl->alive.load(std::memory_order_acquire) &&
        oldCtrl->controller != nullptr) {
      oldCtrl->controller->unregisterProcessor(araRegistration);
      oldCtrl->controller->releaseEditorProcessor(araRegistration);
      oldCtrl->controller->releaseOwningProcessor(araRegistration);
    }
  }

  refreshOriginalPlayback();
  if (dc) {
    dc->registerProcessor(araRegistration);
    dc->setOwningProcessor(araRegistration);
  }
}

void PitchNetAudioProcessor::publishPersistentProjectSnapshot(
    const Project &project) {
  if (araDocumentController)
    araDocumentController->setDocumentProjectSnapshot(project);
}

void PitchNetAudioProcessor::ensureHeadlessAraBinding() {
  // Establish the document-controller binding (not only when the editor opens)
  // so loading a saved project with the UI closed still wires the playback
  // renderer to the realtime processor and can restore project state.
  if (auto *pr = getPlaybackRenderer<PitchNetPlaybackRenderer>()) {
    if (auto *dc = pr->getDocController()) {
      setAraDocumentController(dc);
    }
  }

  // Build the headless playback buffer. Called from prepareToPlay too, so the
  // realtime processor's sample rate is already the host rate and invalidate()
  // resamples the snapshot correctly (otherwise playback walks off a wrong-rate
  // buffer and falls back to the buzzing raw-source path).
  bindRealtimeProcessorHeadless();
}

void PitchNetAudioProcessor::didBindToARA() noexcept {
  juce::AudioProcessorARAExtension::didBindToARA();
  ensureHeadlessAraBinding();
  if (ipcBridge)
    ipcBridge->refreshDescriptorAsync();
}

PitchNetAudioProcessor::~PitchNetAudioProcessor() {
  {
    if (lifetimeGate) {
      lifetimeGate->alive.store(false, std::memory_order_release);
      std::lock_guard<std::mutex> execLock(lifetimeGate->execMutex);
      lifetimeGate->owner = nullptr;
    }
    std::shared_ptr<GhostPublishTarget> target;
    {
      const juce::SpinLock::ScopedLockType lock(hostTrackNameLock);
      target = ghostPublishTarget;
    }
    if (target) {
      target->alive.store(false, std::memory_order_release);
      std::lock_guard<std::mutex> execLock(target->execMutex);
      target->owner = nullptr;
    }
  }
  removeGhostNoteSummary();

  // Detach from the shared ARA document controller BEFORE tearing down ipcBridge
  // or worker members so concurrent controller lookups/callbacks cannot race
  // against a half-destroyed processor.
  std::shared_ptr<AraControllerLifetime> oldCtrl;
  {
    std::lock_guard<std::recursive_mutex> lk(araRegistration->lifecycleMutex);
    araRegistration->alive.store(false, std::memory_order_release);
    araRegistration->processor = nullptr;
    oldCtrl = std::move(araRegistration->boundController);
    araDocumentController = nullptr;
  }
  if (oldCtrl) {
    std::lock_guard<std::mutex> ctrlLock(oldCtrl->mutex);
    if (oldCtrl->alive.load(std::memory_order_acquire) &&
        oldCtrl->controller != nullptr) {
      oldCtrl->controller->unregisterProcessor(araRegistration);
      oldCtrl->controller->releaseEditorProcessor(araRegistration);
      oldCtrl->controller->releaseOwningProcessor(araRegistration);
    }
  }

  ipcBridge.reset();
  captureDrainTimer.stopTimer();
  captureTakeLauncher.cancelPendingUpdate();
  hostUiSyncUpdater.cancelPendingUpdate();
  paramSyncUpdater.cancelPendingUpdate();
  CAPTURE_DIAG("processor destroyed this=" + CAPTURE_DIAG_ID(this) +
               " state=" + captureDiagStateName(multiRegionCapture->getState()) +
               " regions=" +
               juce::String(static_cast<int>(multiRegionCapture->getRegionCount())));
  // Cancel every backend before member destruction starts joining workers.
  polyphonicRestoreCancel->store(true);
  if (polyphonicRestorePool)
    polyphonicRestorePool->removeAllJobs(true, 10000);
  for (auto& entry : modificationRenders)
    if (entry.second.controller) entry.second.controller->requestShutdown();
  modificationRenders.clear();
  if (araAnalysisController)
    araAnalysisController->requestShutdown();
  if (araIncrementalAnalysisController)
    araIncrementalAnalysisController->requestShutdown();
  if (regionCanvasController)
    regionCanvasController->requestShutdown();

  cancelPendingUpdate();
}
#else
void PitchNetAudioProcessor::changeAraTrackAnalysisMode(const AnalysisModeState &) {}
bool PitchNetAudioProcessor::activeAraTrackHasEdits() { return false; }

void PitchNetAudioProcessor::publishPersistentProjectSnapshot(
    const Project &) {}

PitchNetAudioProcessor::~PitchNetAudioProcessor() {
  {
    if (lifetimeGate) {
      lifetimeGate->alive.store(false, std::memory_order_release);
      std::lock_guard<std::mutex> execLock(lifetimeGate->execMutex);
      lifetimeGate->owner = nullptr;
    }
    std::shared_ptr<GhostPublishTarget> target;
    {
      const juce::SpinLock::ScopedLockType lock(hostTrackNameLock);
      target = ghostPublishTarget;
    }
    if (target) {
      target->alive.store(false, std::memory_order_release);
      std::lock_guard<std::mutex> execLock(target->execMutex);
      target->owner = nullptr;
    }
  }
  removeGhostNoteSummary();
  ipcBridge.reset();
  captureDrainTimer.stopTimer();
  captureTakeLauncher.cancelPendingUpdate();
  hostUiSyncUpdater.cancelPendingUpdate();
  paramSyncUpdater.cancelPendingUpdate();
  CAPTURE_DIAG("processor destroyed this=" + CAPTURE_DIAG_ID(this) +
               " state=" + captureDiagStateName(multiRegionCapture->getState()) +
               " regions=" +
               juce::String(static_cast<int>(multiRegionCapture->getRegionCount())));
  polyphonicRestoreCancel->store(true);
  if (polyphonicRestorePool)
    polyphonicRestorePool->removeAllJobs(true, 10000);
  for (auto& entry : modificationRenders)
    if (entry.second.controller) entry.second.controller->requestShutdown();
  modificationRenders.clear();
  if (araAnalysisController)
    araAnalysisController->requestShutdown();
  if (araIncrementalAnalysisController)
    araIncrementalAnalysisController->requestShutdown();
  if (regionCanvasController)
    regionCanvasController->requestShutdown();
  cancelPendingUpdate();
}
#endif
