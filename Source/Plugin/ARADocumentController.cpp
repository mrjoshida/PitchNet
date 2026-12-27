#include "ARADocumentController.h"
#include "../Utils/AudioResampler.h"

#if JucePlugin_Enable_ARA

#include "../Models/ProjectSerializer.h"
#include "../Utils/Constants.h"
#include "PluginProcessor.h"
#include "PitchNetAudioModification.h"
#include "../UI/IMainView.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "AraDiagnostics.h"

juce::String
pitchnetModificationKey(const juce::ARAAudioModification &modification) {
  // The modification mints a process-local serial at construction and owns it
  // for its lifetime. Deliberately not getPersistentID(): that string is an
  // archive-reconnection token which hosts are permitted to change on a live
  // object, and REAPER does so on a project's first save.
  if (const auto *pitchModification =
          dynamic_cast<const PitchNetAudioModification *>(&modification))
    return pitchModification->getLiveKey();
  return {};
}

juce::String pitchnetRegionKey(const juce::ARAPlaybackRegion &region) {
  const auto *modification = region.getAudioModification();
  if (modification == nullptr)
    return {};

  // Every region referencing a modification is a window onto the same edit
  // layer, so they all resolve to one key. Splitting a clip therefore costs
  // nothing - the new regions already find the edits through the modification
  // they share.
  return pitchnetModificationKey(*modification);
}

juce::String pitchnetRegionSelector(const juce::ARAPlaybackRegion &region) {
  const auto *modification = region.getAudioModification();
  if (modification == nullptr)
    return {};

  // Modification live key first so siblings group together in a log; the
  // region's live serial distinguishes them. No persistent ID here either - the
  // selector would inherit the same instability. Every region is created by
  // doCreatePlaybackRegion(), so the cast only fails for a region we did not
  // make, which then has no selector rather than a reusable one.
  const auto *pitchRegion =
      dynamic_cast<const PitchNetPlaybackRegion *>(&region);
  if (pitchRegion == nullptr)
    return {};
  return pitchnetModificationKey(*modification) + "#" +
         juce::String(pitchRegion->getLiveSerial());
}

namespace {
constexpr juce::int64 kPitchNetAraModificationArchiveMagic =
    -0x504E41524D4F444LL; // -PNARMOD
// Alpha archive layout: one document-level project archive, followed by
// per-modification region projects and processed audio.
// v4: projects are stored in AUDIO MODIFICATION time, not timeline time, and
// identity is the modification rather than the playback region. v3 payloads are
// read for stream alignment only and then discarded - their note frames and
// waveforms are timeline-anchored, so reusing them here would place edits and
// rendered audio at the wrong offset. Affected modifications simply re-analyse.
constexpr int kPitchNetAraModificationArchiveVersion = 4;
constexpr int kPitchNetAraFirstModificationTimeArchiveVersion = 4;

juce::AudioBuffer<float> resampleAuditionBuffer(
    const juce::AudioBuffer<float> &source, double sourceRate,
    double destinationRate) {
  if (source.getNumSamples() <= 0 || !std::isfinite(sourceRate) ||
      !std::isfinite(destinationRate) || sourceRate <= 0.0 ||
      destinationRate <= 0.0 ||
      juce::approximatelyEqual(sourceRate, destinationRate)) {
    juce::AudioBuffer<float> copy;
    copy.makeCopyOf(source);
    return copy;
  }

  const int outputSamples = std::max(
      1, static_cast<int>(std::lround(source.getNumSamples() *
                                       destinationRate / sourceRate)));
  juce::AudioBuffer<float> output(source.getNumChannels(), outputSamples);
  for (int channel = 0; channel < source.getNumChannels(); ++channel) {
    const auto *input = source.getReadPointer(channel);
    auto *destination = output.getWritePointer(channel);
    for (int sample = 0; sample < outputSamples; ++sample) {
      const double inputPosition = std::min(
          static_cast<double>(source.getNumSamples() - 1),
          sample * sourceRate / destinationRate);
      const int left = static_cast<int>(inputPosition);
      const int right = std::min(source.getNumSamples() - 1, left + 1);
      const float fraction = static_cast<float>(inputPosition - left);
      const float leftSample = std::isfinite(input[left]) ? input[left] : 0.0f;
      const float rightSample = std::isfinite(input[right]) ? input[right] : 0.0f;
      const float value = leftSample + fraction * (rightSample - leftSample);
      destination[sample] = std::isfinite(value) ? value : 0.0f;
    }
  }
  return output;
}

bool readPlaybackRegionIntoBlock(
    juce::ARAPlaybackRegion *region, juce::ARAAudioSourceReader &reader,
    double outputSampleRate, juce::int64 blockStartSample,
    juce::AudioBuffer<float> &buffer, AraResamplingState *state = nullptr) {
  if (!region || !region->getAudioModification() || outputSampleRate <= 0.0)
    return false;

  auto *source = region->getAudioModification()->getAudioSource();
  if (!source || source->getSampleRate() <= 0.0)
    return false;

  const juce::Range<double> blockRange(
      static_cast<double>(blockStartSample) / outputSampleRate,
      static_cast<double>(blockStartSample + buffer.getNumSamples()) /
          outputSampleRate);
  const auto intersection =
      juce::Range<double>(region->getStartInPlaybackTime(),
                          region->getEndInPlaybackTime())
          .getIntersectionWith(blockRange);
  if (intersection.isEmpty())
    return false;

  const double sourceRate = source->getSampleRate();
  const auto sourceStart = region->getStartInAudioModificationSamples() +
      static_cast<juce::int64>(std::llround(
          (intersection.getStart() - region->getStartInPlaybackTime()) *
          sourceRate));
  const int outputStart = static_cast<int>(std::llround(
      (intersection.getStart() - blockRange.getStart()) * outputSampleRate));
  const int outputLength = std::min(
      buffer.getNumSamples() - outputStart,
      static_cast<int>(std::llround(intersection.getLength() *
                                    outputSampleRate)));
  if (outputStart < 0 || outputLength <= 0)
    return false;

  const int sourceChannels = source->getChannelCount();
  if (juce::approximatelyEqual(sourceRate, outputSampleRate))
    return reader.read(&buffer, outputStart, outputLength, sourceStart, true,
                       sourceChannels > 1);

  const double ratio = sourceRate / outputSampleRate;

  // Persistent resampler: continue reading from state.nextSourceSample and keep
  // interpolator phase across blocks; reset only on ratio change or a playhead
  // jump. Falls back to a fresh interpolator per call when state is null.
  juce::int64 readStart = sourceStart;
  if (state != nullptr) {
    const auto absoluteOutputStart = blockStartSample + outputStart;
    if (!state->initialised || !juce::approximatelyEqual(state->ratio, ratio) ||
        state->lastRenderedOutputEnd != absoluteOutputStart) {
      state->interpolators.clear();
      state->interpolators.reserve(
          static_cast<size_t>(std::max(1, buffer.getNumChannels())));
      for (int i = 0; i < std::max(1, buffer.getNumChannels()); ++i)
        state->interpolators.emplace_back();
      state->nextSourceSample = sourceStart;
      state->lastRenderedOutputEnd = absoluteOutputStart;
      state->ratio = ratio;
      state->initialised = true;
    }
    readStart = state->nextSourceSample;
  }

  const int sourceLength =
      std::max(1, static_cast<int>(std::ceil(outputLength * ratio)) + 16);
  juce::AudioBuffer<float> sourceBuffer(buffer.getNumChannels(), sourceLength);
  sourceBuffer.clear();
  if (!reader.read(&sourceBuffer, 0, sourceLength, readStart, true,
                   sourceChannels > 1))
    return false;

  int inputSamplesUsed = 0;
  for (int ch = 0; ch < buffer.getNumChannels(); ++ch) {
    juce::LagrangeInterpolator localInterpolator;
    juce::LagrangeInterpolator &interpolator =
        state != nullptr ? state->interpolators[static_cast<size_t>(ch)]
                         : localInterpolator;
    const int used = interpolator.process(
        ratio,
        sourceBuffer.getReadPointer(
            std::min(ch, sourceBuffer.getNumChannels() - 1)),
        buffer.getWritePointer(ch, outputStart), outputLength);
    inputSamplesUsed = std::max(inputSamplesUsed, used);
  }
  if (state != nullptr) {
    state->nextSourceSample += inputSamplesUsed;
    state->lastRenderedOutputEnd = blockStartSample + outputStart + outputLength;
  }
  return true;
}

// Mix a region's pre-rendered PROCESSED audio into the output at its timeline
// position. Mirrors readPlaybackRegionIntoBlock but sources from an in-memory
// buffer and adds into the output so multiple regions sum. processed[0]
// corresponds to modification sample processedStartInModification (the
// region's start in its modification when the audio was rendered); if the
// region has since been trimmed or shifted within its modification, the read
// position is offset so the processed audio stays aligned with the source
// material instead of anchoring blindly to the region's current start (which
// played the wrong part of the take after a trim). Ranges the processed audio
// does not cover return false so the caller falls back to the raw source.
// Returns true if anything was mixed.
static bool mixProcessedRegionAudio(juce::AudioBuffer<float> &buffer,
                                    const juce::ARAPlaybackRegion &region,
                                    const juce::AudioBuffer<float> &processed,
                                    double processedRate,
                                    juce::int64 processedStartInModification,
                                    double modificationSampleRate,
                                    double outputSampleRate,
                                    juce::int64 blockStartSample,
                                    AraResamplingState *state = nullptr) {
  if (processedRate <= 0.0 || outputSampleRate <= 0.0 ||
      processed.getNumSamples() <= 0)
    return false;

  const juce::Range<double> blockRange(
      static_cast<double>(blockStartSample) / outputSampleRate,
      static_cast<double>(blockStartSample + buffer.getNumSamples()) /
          outputSampleRate);
  const auto intersection =
      juce::Range<double>(region.getStartInPlaybackTime(),
                          region.getEndInPlaybackTime())
          .getIntersectionWith(blockRange);
  if (intersection.isEmpty())
    return false;

  // Seconds (in modification time) between the region's current start and the
  // start the processed audio was rendered for. Positive when the region's
  // left edge was trimmed later into the take.
  const double modificationOffsetSeconds =
      modificationSampleRate > 0.0
          ? static_cast<double>(region.getStartInAudioModificationSamples() -
                                processedStartInModification) /
                modificationSampleRate
          : 0.0;

  const auto sourceStart = static_cast<juce::int64>(std::llround(
      ((intersection.getStart() - region.getStartInPlaybackTime()) +
       modificationOffsetSeconds) *
      processedRate));
  const int outputStart = static_cast<int>(std::llround(
      (intersection.getStart() - blockRange.getStart()) * outputSampleRate));
  const int outputLength = std::min(
      buffer.getNumSamples() - outputStart,
      static_cast<int>(std::llround(intersection.getLength() * outputSampleRate)));
  if (outputStart < 0 || outputLength <= 0 || sourceStart < 0 ||
      sourceStart >= processed.getNumSamples())
    return false;

  if (juce::approximatelyEqual(processedRate, outputSampleRate)) {
    const int samplesToCopy =
        std::min(outputLength,
                 processed.getNumSamples() - static_cast<int>(sourceStart));
    if (samplesToCopy <= 0)
      return false;
    for (int ch = 0; ch < buffer.getNumChannels(); ++ch)
      buffer.addFrom(ch, outputStart, processed,
                     std::min(ch, processed.getNumChannels() - 1),
                     static_cast<int>(sourceStart), samplesToCopy);
    return true;
  }

  const double ratio = processedRate / outputSampleRate;

  // Persistent resampler: continue from state.nextSourceSample and keep phase
  // across blocks; reset on ratio change or playhead jump. Fresh per call when
  // state is null.
  juce::int64 readStart = sourceStart;
  if (state != nullptr) {
    const auto absoluteOutputStart = blockStartSample + outputStart;
    if (!state->initialised || !juce::approximatelyEqual(state->ratio, ratio) ||
        state->lastRenderedOutputEnd != absoluteOutputStart) {
      state->interpolators.clear();
      state->interpolators.reserve(
          static_cast<size_t>(std::max(1, buffer.getNumChannels())));
      for (int i = 0; i < std::max(1, buffer.getNumChannels()); ++i)
        state->interpolators.emplace_back();
      state->nextSourceSample = sourceStart;
      state->lastRenderedOutputEnd = absoluteOutputStart;
      state->ratio = ratio;
      state->initialised = true;
    }
    readStart = state->nextSourceSample;
  }
  if (readStart < 0 || readStart >= processed.getNumSamples())
    return false;

  const int sourceLength =
      std::max(1, static_cast<int>(std::ceil(outputLength * ratio)) + 16);
  const int copyLen = std::min(
      sourceLength, processed.getNumSamples() - static_cast<int>(readStart));
  if (copyLen <= 0)
    return false;

  juce::AudioBuffer<float> sourceBuffer(std::max(1, processed.getNumChannels()),
                                        sourceLength);
  sourceBuffer.clear();
  for (int ch = 0; ch < sourceBuffer.getNumChannels(); ++ch)
    sourceBuffer.copyFrom(ch, 0, processed,
                          std::min(ch, processed.getNumChannels() - 1),
                          static_cast<int>(readStart), copyLen);

  juce::AudioBuffer<float> resampled(buffer.getNumChannels(), outputLength);
  resampled.clear();
  int inputSamplesUsed = 0;
  for (int ch = 0; ch < buffer.getNumChannels(); ++ch) {
    juce::LagrangeInterpolator localInterpolator;
    juce::LagrangeInterpolator &interpolator =
        state != nullptr ? state->interpolators[static_cast<size_t>(ch)]
                         : localInterpolator;
    const int used = interpolator.process(
        ratio,
        sourceBuffer.getReadPointer(
            std::min(ch, sourceBuffer.getNumChannels() - 1)),
        resampled.getWritePointer(ch), outputLength);
    inputSamplesUsed = std::max(inputSamplesUsed, used);
  }
  for (int ch = 0; ch < buffer.getNumChannels(); ++ch)
    buffer.addFrom(ch, outputStart, resampled, ch, 0, outputLength);
  if (state != nullptr) {
    state->nextSourceSample += inputSamplesUsed;
    state->lastRenderedOutputEnd = blockStartSample + outputStart + outputLength;
  }
  return true;
}
} // namespace

//==============================================================================
// PitchNetPlaybackRenderer
//==============================================================================

PitchNetDocumentController *
PitchNetPlaybackRenderer::getDocController() const {
  auto *docController = getDocumentController();
  return juce::ARADocumentControllerSpecialisation::
      getSpecialisedDocumentController<PitchNetDocumentController>(
          docController);
}

void PitchNetPlaybackRenderer::prepareToPlay(
    double sampleRateIn, int maxBlockSize, int numChannelsIn,
    juce::AudioProcessor::ProcessingPrecision,
    AlwaysNonRealtime alwaysNonRealtime) {
  sampleRate = sampleRateIn;
  numChannels = numChannelsIn;
  tempBuffer =
      std::make_unique<juce::AudioBuffer<float>>(numChannels, maxBlockSize);

  bool useBuffered = (alwaysNonRealtime == AlwaysNonRealtime::no);
  juce::ignoreUnused(useBuffered);

  if (auto *docCtrl = getDocController()) {
    docCtrl->ensureHeadlessPlaybackBinding();
    docCtrl->prepareDocumentPlayback(sampleRate, maxBlockSize);
    docCtrl->processPlaybackRegions(getPlaybackRegions(), sampleRate);
    docCtrl->drainPendingDescriptorRefreshes();
  }

  // Readers and resampler slots for the regions assigned so far. Regions the
  // host assigns later arrive via didAddPlaybackRegion(), also on the model
  // thread, so processBlock() never has to allocate.
  for (auto *region : getPlaybackRegions<juce::ARAPlaybackRegion>())
    ensureRenderResourcesFor(region);
}

void PitchNetPlaybackRenderer::releaseResources() {
  readers.clear();
  rawResamplingStates.clear();
  processedResamplingStates.clear();
  tempBuffer.reset();
}

void PitchNetPlaybackRenderer::ensureRenderResourcesFor(
    juce::ARAPlaybackRegion *region) {
  // Model thread only (prepareToPlay and region assignment). Allocating the
  // reader and both resampler slots here is what keeps processBlock()
  // allocation-free.
  if (region == nullptr)
    return;

  rawResamplingStates.try_emplace(region);
  processedResamplingStates.try_emplace(region);

  auto *modification = region->getAudioModification();
  auto *source =
      modification != nullptr ? modification->getAudioSource() : nullptr;
  if (source != nullptr && readers.find(source) == readers.end())
    readers.emplace(source,
                    std::make_unique<juce::ARAAudioSourceReader>(source));

  ARA_DIAG("renderResources region=" + ARA_DIAG_PTR(region) +
           " mod=" + ARA_DIAG_PTR(modification) + " readerOk=" +
           juce::String(source != nullptr &&
                        readers.find(source) != readers.end() ? 1 : 0));
}

void PitchNetPlaybackRenderer::didAddPlaybackRegion(
    ARA::PlugIn::PlaybackRegion *playbackRegion) noexcept {
  ensureRenderResourcesFor(
      static_cast<juce::ARAPlaybackRegion *>(playbackRegion));
  if (auto *docCtrl = getDocController())
    docCtrl->markDescriptorsDirty();
}

void PitchNetPlaybackRenderer::willRemovePlaybackRegion(
    ARA::PlugIn::PlaybackRegion *playbackRegion) noexcept {
  // Drop resampler state keyed by this pointer so a later region that reuses
  // the address cannot inherit it. Readers are keyed by audio source and are
  // cleared in releaseResources().
  auto *region = static_cast<juce::ARAPlaybackRegion *>(playbackRegion);
  rawResamplingStates.erase(region);
  processedResamplingStates.erase(region);
  if (auto *docCtrl = getDocController())
    docCtrl->markDescriptorsDirty();
}

bool PitchNetPlaybackRenderer::renderProcessedRegions(
    juce::AudioBuffer<float> &buffer, juce::int64 timeInSamples,
    int numSamples) {
  // Per-region playback (VocalNet's model): a region that was CHANGED plays
  // the processed audio stored on its ARA modification; a region that was NOT
  // changed plays its raw ARA source. This is per-region and works with the
  // editor closed. The output buffer must already be cleared; regions sum into
  // it.
  bool renderedAny = false;

  const juce::Range<double> blockRange(
      static_cast<double>(timeInSamples) / sampleRate,
      static_cast<double>(timeInSamples + numSamples) / sampleRate);

  for (auto *region : getPlaybackRegions<juce::ARAPlaybackRegion>()) {
    if (!region || !region->getAudioModification())
      continue;

    const bool intersectsBlock =
        !juce::Range<double>(region->getStartInPlaybackTime(),
                             region->getEndInPlaybackTime())
             .getIntersectionWith(blockRange)
             .isEmpty();

    bool renderedRegion = false;
    auto *docController = getDocController();

    // In note assignment mode the clip on the canvas plays its source (the
    // raw path below), as the standalone app does.
    if (auto *modification =
            region->getAudioModification<PitchNetAudioModification>();
        modification != nullptr &&
        !(docController != nullptr && docController->playsOriginal(modification))) {
      const auto lock = modification->tryLockProcessedAudio();
      if (lock.isLocked()) {
        // The modification owns one processed buffer and every region
        // referencing it is a window onto that one edit layer, so they all
        // render from it. This replaces the former per-region rule, which
        // existed when regions owned their own state and a shared fallback
        // would have made an unedited region play an edited sibling's audio.
        const auto *data = modification->getProcessedData();
        if (data != nullptr && data->hasAudio()) {
          auto *source = modification->getAudioSource();
          const double modificationRate =
              source != nullptr ? source->getSampleRate() : 0.0;
          // Never operator[] here: it would insert and allocate on the audio
          // thread. A missing slot degrades resampling quality for a block
          // rather than dropping the region.
          auto processedState = processedResamplingStates.find(region);
          renderedRegion = mixProcessedRegionAudio(
              buffer, *region, data->audio, data->sampleRate,
              data->startSampleInModification, modificationRate, sampleRate,
              timeInSamples,
              processedState != processedResamplingStates.end()
                  ? &processedState->second
                  : nullptr);
        }
      }
    }

    bool rawAttempted = false;
    bool rawHadResources = false;

    if (!renderedRegion && intersectsBlock) {
      auto *source = region->getAudioModification()->getAudioSource();
      auto it = source != nullptr ? readers.find(source) : readers.end();
      auto rawState = rawResamplingStates.find(region);
      rawAttempted = true;
      rawHadResources =
          (it != readers.end() && rawState != rawResamplingStates.end());
      // Resources are created on the model thread by ensureRenderResourcesFor().
      // A missing resampler slot must not mean silence: readPlaybackRegionIntoBlock
      // accepts a null state and falls back to a fresh interpolator per call, which
      // allocates nothing. Only a missing reader forces us to skip.
      if (it != readers.end()) {
        AraResamplingState *rawStatePtr =
            rawState != rawResamplingStates.end() ? &rawState->second : nullptr;
        if (tempBuffer != nullptr && tempBuffer->getNumSamples() >= numSamples) {
          tempBuffer->clear();
          if (readPlaybackRegionIntoBlock(region, *it->second, sampleRate,
                                          timeInSamples, *tempBuffer,
                                          rawStatePtr)) {
            for (int ch = 0; ch < std::min(buffer.getNumChannels(),
                                           tempBuffer->getNumChannels());
                 ++ch)
              buffer.addFrom(ch, 0, *tempBuffer, ch, 0, numSamples);
            renderedRegion = true;
          }
        }
      }
    }


    renderedAny = renderedAny || renderedRegion;
  }

  return renderedAny;
}

bool PitchNetPlaybackRenderer::processBlock(
    juce::AudioBuffer<float> &buffer, juce::AudioProcessor::Realtime realtime,
    const juce::AudioPlayHead::PositionInfo &posInfo) noexcept {
  // Get document controller for accessing MainComponent
  auto *docCtrl = getDocController();
  if (!docCtrl) {
    buffer.clear();
    return true;
  }

  // Produce nothing while the host is mutating the model graph: any region
  // this block would read may be freed before the block finishes.
  //
  // "Nothing" has to mean silence, not passthrough. Every other exit from this
  // function clears, and neither processBlockForARA() nor the processor's ARA
  // branch clears afterwards, so returning early without clearing would hand
  // the host's own input buffer to the output for the length of an editing
  // cycle.
  const auto processingLock = docCtrl->getProcessingLock();
  if (!processingLock.isLocked()) {
    buffer.clear();
    return true;
  }

  auto timeInSamples = posInfo.getTimeInSamples().orFallback(0);
  bool isPlaying = posInfo.getIsPlaying();
  int numSamples = buffer.getNumSamples();
  const bool shouldSyncUi = (realtime == juce::AudioProcessor::Realtime::yes);
  const bool hasPlaybackRegions = !getPlaybackRegions().empty();

  syncHostLoopState(docCtrl, posInfo, shouldSyncUi);
  syncHostPosition(docCtrl, posInfo, isPlaying, numSamples, shouldSyncUi);

  auto notifyHostStopped = [&]() {
    if (shouldSyncUi && docCtrl && docCtrl->getMainComponent()) {
      auto state = hostUiSyncState;
      if (!state->stoppedPending.exchange(true)) {
        juce::Component::SafePointer<juce::Component> safeMain(
            docCtrl->getMainComponent()->getComponent());
        juce::MessageManager::callAsync([safeMain, state]() {
          state->stoppedPending.store(false);
          if (auto *view = dynamic_cast<IMainView *>(safeMain.getComponent()))
            view->notifyHostStopped();
        });
      }
    }
  };

  auto notifyHostPlayState = [&](bool playing) {
    if (shouldSyncUi && docCtrl && docCtrl->getMainComponent()) {
      auto state = hostUiSyncState;
      if (state->latestPlaying.exchange(playing) == playing)
        return;

      if (!state->playStatePending.exchange(true)) {
        juce::Component::SafePointer<juce::Component> safeMain(
            docCtrl->getMainComponent()->getComponent());
        juce::MessageManager::callAsync([safeMain, state]() {
          state->playStatePending.store(false);
          if (auto *view = dynamic_cast<IMainView *>(safeMain.getComponent()))
            view->updateHostPlaybackState(state->latestPlaying.load());
        });
      }
    }
  };

  if (!isPlaying) {
    notifyHostPlayState(false);
    notifyHostStopped();
    buffer.clear();
    return true;
  }

  if (!hasPlaybackRegions) {
    notifyHostPlayState(true);
    buffer.clear();
    return true;
  }

  notifyHostPlayState(true);

  // ARA transport playback is strictly per-region (VocalNet's model): a region
  // plays either the processed audio stored on its AudioModification (if it
  // was changed) or its raw ARA source (if not). The realtime playback engine
  // is deliberately NOT part of this path — it holds a single (edited/composite)
  // project shared across all plugin instances, so voicing it here bled the
  // wrong audio across tracks and masked publication bugs.
  buffer.clear();
  renderProcessedRegions(buffer, timeInSamples, numSamples);
  return true;
}

//==============================================================================
// PitchNetEditorRenderer
//==============================================================================

PitchNetDocumentController *PitchNetEditorRenderer::getDocController() const {
  auto *docController = getDocumentController();
  return juce::ARADocumentControllerSpecialisation::
      getSpecialisedDocumentController<PitchNetDocumentController>(
          docController);
}

PitchNetEditorRenderer::~PitchNetEditorRenderer() {
  for (auto *sequence : listenedRegionSequences)
    sequence->removeListener(this);
}

void PitchNetEditorRenderer::prepareToPlay(
    double sampleRateIn, int, int numChannelsIn,
    juce::AudioProcessor::ProcessingPrecision,
    AlwaysNonRealtime alwaysNonRealtime) {
  sampleRate = sampleRateIn;
  numChannels = numChannelsIn;
  previewBuffer = std::make_shared<juce::AudioBuffer<float>>(
      numChannels, static_cast<int>(std::ceil(sampleRate)));
  previewBuffer->clear();
  previousPreviewBuffer.reset();
  lastAuditionBuffer.reset();
  previousPreviewLoopPosition = 0;
  previewTransitionRemaining = 0;
  previewTransitionTotal = 0;
  lastPreviewStartTime = -1.0;
  lastPreviewEndTime = -1.0;
  lastPreviewRegion = nullptr;
  lastPreviewRenderProducedAudio = false;
  wasPreviewing = false;
  if (auto *docCtrl = getDocController())
    docCtrl->getPreviewState().editorRendererSampleRate.store(sampleRate);
  previewLoopRange = {};
  previewLoopPosition = 0;

  readers.clear();
  mayCreateReadersWhileRendering = (alwaysNonRealtime == AlwaysNonRealtime::yes);
  if (alwaysNonRealtime == AlwaysNonRealtime::yes)
    return;

  for (auto *region : getPlaybackRegions<juce::ARAPlaybackRegion>())
    ensureReaderFor(region);

  // Readers may have appeared. Release last, after every reader is in place, so
  // a render thread that observes the new generation also observes the readers.
  readerConfigGeneration.fetch_add(1, std::memory_order_release);
  if (auto *docCtrl = getDocController()) {
    docCtrl->drainPendingDescriptorRefreshes();
    asyncConfigCallback.startConfigure();
  }
}

void PitchNetEditorRenderer::ensureReaderFor(juce::ARAPlaybackRegion *region) {
  // Model thread only (prepareToPlay and region assignment).
  if (region == nullptr || region->getAudioModification() == nullptr)
    return;

  auto *source = region->getAudioModification()->getAudioSource();
  if (source != nullptr && readers.find(source) == readers.end())
    readers.emplace(source,
                    std::make_unique<juce::ARAAudioSourceReader>(source));
}

void PitchNetEditorRenderer::didAddPlaybackRegion(
    ARA::PlugIn::PlaybackRegion *) noexcept {
  // Do not touch the reader map here: this call is allowed while rendering, so
  // processBlock() may be reading it right now. Defer to configure().
  asyncConfigCallback.startConfigure();
  if (auto *docCtrl = getDocController())
    docCtrl->markDescriptorsDirty();
}

void PitchNetEditorRenderer::willRemovePlaybackRegion(
    ARA::PlugIn::PlaybackRegion *) noexcept {
  asyncConfigCallback.startConfigure();
  if (auto *docCtrl = getDocController())
    docCtrl->markDescriptorsDirty();
}

void PitchNetEditorRenderer::didAddRegionSequence(
    ARA::PlugIn::RegionSequence *regionSequence) noexcept {
  auto *sequence = static_cast<juce::ARARegionSequence *>(regionSequence);
  if (sequence != nullptr && listenedRegionSequences.insert(sequence).second)
    sequence->addListener(this);
  asyncConfigCallback.startConfigure();
  if (auto *docCtrl = getDocController())
    docCtrl->markDescriptorsDirty();
}

void PitchNetEditorRenderer::willRemoveRegionSequence(
    ARA::PlugIn::RegionSequence *regionSequence) noexcept {
  auto *sequence = static_cast<juce::ARARegionSequence *>(regionSequence);
  if (sequence != nullptr && listenedRegionSequences.erase(sequence) > 0)
    sequence->removeListener(this);
  if (auto *docCtrl = getDocController())
    docCtrl->markDescriptorsDirty();
}

void PitchNetEditorRenderer::didAddPlaybackRegionToRegionSequence(
    juce::ARARegionSequence *, juce::ARAPlaybackRegion *) {
  // A region appearing in a sequence this renderer already previews needs a
  // reader too, and arrives without didAddPlaybackRegion() being called.
  asyncConfigCallback.startConfigure();
}

void PitchNetEditorRenderer::configure() {
  // Message thread, holding asyncConfigCallback's lock exclusively, so
  // processBlock() cannot be inside the reader map while it is rewritten.
  if (mayCreateReadersWhileRendering)
    return;

  forEachAssignedPlaybackRegion([this](juce::ARAPlaybackRegion *region) {
    ensureReaderFor(region);
    return true;
  });

  // REAPER can ask for a preview of a region it never assigned to this
  // renderer, and processBlock() honours that (see previewRegionIsAssigned).
  // Such a region is in neither list above, so prepare its reader explicitly.
  if (auto *docCtrl = getDocController())
    ensureReaderFor(docCtrl->getPreviewState().previewedRegion.load());

  // Readers may have appeared. Released last, after every reader is in place,
  // so a render thread that observes the new generation also observes the
  // readers. This is the late-reader path a silent preview waits on -
  // prepareToPlay() bumps it too, but a preview requested after that point is
  // only rescued from here.
  readerConfigGeneration.fetch_add(1, std::memory_order_release);
  if (auto *docCtrl = getDocController()) {
    docCtrl->drainPendingDescriptorRefreshes();
    docCtrl->flushPendingAraRegionProjects();
  }
}

void PitchNetEditorRenderer::releaseResources() {
  readers.clear();
  previewBuffer.reset();
}

bool PitchNetEditorRenderer::readPlaybackRangeIntoBuffer(
    juce::Range<double> playbackRange, juce::ARAPlaybackRegion *region,
    juce::AudioBuffer<float> &buffer) {
  if (!region || !region->getAudioModification())
    return false;

  auto *audioModification = region->getAudioModification();
  auto *source = audioModification->getAudioSource();
  if (!source || source->getSampleRate() <= 0.0 || source->getChannelCount() <= 0)
    return false;

  auto sourceRange = juce::Range<double>(region->getStartInPlaybackTime(),
                                         region->getEndInPlaybackTime())
                         .getIntersectionWith(playbackRange);
  if (sourceRange.isEmpty())
    return false;

  auto it = readers.find(source);
  if (it == readers.end()) {
    // Reached from processBlock() via renderPreviewBuffer(). On a realtime
    // thread a miss means this region has no reader yet: give up rather than
    // allocate. Offline rendering is not realtime and has no pre-made readers,
    // so it is allowed to create one here.
    if (!mayCreateReadersWhileRendering)
      return false;
    it = readers.emplace(source, std::make_unique<juce::ARAAudioSourceReader>(
                                     source))
             .first;
  }

  const auto sourceSampleRate = source->getSampleRate();
  const int sourceChannels = source->getChannelCount();
  const auto inputOffset =
      static_cast<juce::int64>(std::llround(
          (sourceRange.getStart() - region->getStartInPlaybackTime()) *
          sourceSampleRate)) +
      region->getStartInAudioModificationSamples();
  const auto outputOffset = static_cast<juce::int64>(std::llround(
      (sourceRange.getStart() - playbackRange.getStart()) * sampleRate));
  const auto readLength = std::min(
      static_cast<juce::int64>(buffer.getNumSamples()) - outputOffset,
      static_cast<juce::int64>(
          std::llround(sourceRange.getLength() * sampleRate)));

  if (readLength <= 0 || outputOffset < 0)
    return false;

  if (juce::approximatelyEqual(sourceSampleRate, sampleRate)) {
    return it->second->read(&buffer, static_cast<int>(outputOffset),
                            static_cast<int>(readLength), inputOffset, true,
                            sourceChannels > 1);
  }

  const double ratio = sourceSampleRate / sampleRate;
  const int sourceSamplesToRead =
      std::max(1, static_cast<int>(std::ceil(readLength * ratio)) + 16);
  juce::AudioBuffer<float> sourceBuffer(buffer.getNumChannels(),
                                        sourceSamplesToRead);
  sourceBuffer.clear();
  if (!it->second->read(&sourceBuffer, 0, sourceSamplesToRead, inputOffset,
                        true, sourceChannels > 1))
    return false;

  for (int ch = 0; ch < buffer.getNumChannels(); ++ch) {
    juce::LagrangeInterpolator interpolator;
    interpolator.process(
        ratio, sourceBuffer.getReadPointer(std::min(ch, sourceChannels - 1)),
        buffer.getWritePointer(ch, static_cast<int>(outputOffset)),
        static_cast<int>(readLength));
  }

  return true;
}

void PitchNetEditorRenderer::renderPreviewBuffer(
    juce::ARAPlaybackRegion *region, double previewStartTime,
    double previewEndTime) {
  if (!previewBuffer) {
    if (region == nullptr || region->getAudioModification() == nullptr)
      return;

    if (auto *source = region->getAudioModification()->getAudioSource()) {
      if (source->getSampleRate() > 0.0)
        sampleRate = source->getSampleRate();
      if (source->getChannelCount() > 0)
        numChannels = source->getChannelCount();
    }

    previewBuffer = std::make_shared<juce::AudioBuffer<float>>(
        std::max(1, numChannels),
        static_cast<int>(std::ceil(std::max(1.0, sampleRate))));
    previewLoopRange = {};
    previewLoopPosition = 0;
  }

  const juce::Range<double> regionRange(region->getStartInPlaybackTime(),
                                        region->getEndInPlaybackTime());
  const auto previewRange =
      regionRange.getIntersectionWith({previewStartTime, previewEndTime});
  if (previewRange.isEmpty()) {
    previewLoopRange = {};
    return;
  }

  const auto previewSamples = static_cast<int>(
      std::max<juce::int64>(1, std::llround(previewRange.getLength() *
                                            sampleRate)));
  previewBuffer->setSize(numChannels, previewSamples, false, false, true);
  previewBuffer->clear();

  juce::AudioBuffer<float> input(numChannels, previewBuffer->getNumSamples());
  input.clear();

  bool renderedPreview = false;
  auto *docController = getDocController();
  // In note assignment mode the clip previews its source too.
  if (auto *modification =
          region->getAudioModification<PitchNetAudioModification>();
      modification != nullptr &&
      !(docController != nullptr && docController->playsOriginal(modification))) {
    const auto lock = modification->tryLockProcessedAudio();
    if (lock.isLocked()) {
      // One modification, one processed buffer - see the playback renderer.
      const auto *data = modification->getProcessedData();
      if (data != nullptr && data->hasAudio()) {
        auto *source = modification->getAudioSource();
        const double modificationRate =
            source != nullptr ? source->getSampleRate() : 0.0;
        const auto previewStartSample = static_cast<juce::int64>(
            std::llround(previewRange.getStart() * sampleRate));
        renderedPreview = mixProcessedRegionAudio(
            input, *region, data->audio, data->sampleRate,
            data->startSampleInModification, modificationRate, sampleRate,
            previewStartSample);
      }
    }
  }

  if (!renderedPreview &&
      !readPlaybackRangeIntoBuffer(previewRange, region, input)) {
    previewLoopRange = {};
    return;
  }

  previewBuffer->makeCopyOf(input);

  previewLoopRange = juce::Range<juce::int64>::withStartAndLength(
      0, previewBuffer->getNumSamples());
  previewLoopPosition = previewLoopRange.getStart();
}

void PitchNetEditorRenderer::writePreviewOnce(
    juce::AudioBuffer<float> &buffer) {
  buffer.clear();

  if (!previewBuffer || previewLoopRange.isEmpty()) {
    return;
  }

  const int sourceChannels = previewBuffer->getNumChannels();
  const int channelsToCopy = sourceChannels == 1
                                 ? buffer.getNumChannels()
                                 : std::min(buffer.getNumChannels(), sourceChannels);
  int written = 0;
  while (written < buffer.getNumSamples()) {
    const int available =
        static_cast<int>(previewLoopRange.getEnd() - previewLoopPosition);
    const int toCopy = std::min(buffer.getNumSamples() - written, available);
    for (int ch = 0; ch < channelsToCopy; ++ch) {
      const int sourceChannel = sourceChannels == 1 ? 0 : ch;
      buffer.copyFrom(ch, written, *previewBuffer, sourceChannel,
                      static_cast<int>(previewLoopPosition), toCopy);
    }
    written += toCopy;
    previewLoopPosition += toCopy;
    if (previewLoopPosition >= previewLoopRange.getEnd()) {
      previewLoopRange = {};
      break;
    }
  }

  juce::ignoreUnused(written);
}

void PitchNetEditorRenderer::writePreviewLoop(
    juce::AudioBuffer<float> &buffer) {
  buffer.clear();
  if (!previewBuffer || previewLoopRange.isEmpty())
    return;

  const int sourceChannels = previewBuffer->getNumChannels();
  const int channelsToCopy = sourceChannels == 1
                                 ? buffer.getNumChannels()
                                 : std::min(buffer.getNumChannels(), sourceChannels);
  const int loopStart = static_cast<int>(previewLoopRange.getStart());
  const int loopEnd = static_cast<int>(previewLoopRange.getEnd());
  const int loopLength = loopEnd - loopStart;
  const int crossfade = std::min(8192, std::max(1, loopLength / 2));
  const int crossfadeStart = loopEnd - crossfade;
  auto renderLoopSample = [](const juce::AudioBuffer<float> &source,
                             juce::int64 position, int channel, bool loop) {
    const int length = source.getNumSamples();
    if (length <= 0 || channel < 0 || channel >= source.getNumChannels())
      return 0.0f;
    if (!loop) // played once: silence after the end
      return position >= 0 && position < length
                 ? source.getSample(channel, static_cast<int>(position))
                 : 0.0f;
    position %= length;
    if (position < 0)
      position += length;
    const int overlap = std::min(8192, std::max(1, length / 2));
    const int overlapStart = length - overlap;
    float value = source.getSample(channel, static_cast<int>(position));
    if (position >= overlapStart) {
      const float t = static_cast<float>(position - overlapStart) / overlap;
      value = value * std::cos(t * juce::MathConstants<float>::halfPi) +
              source.getSample(channel, static_cast<int>(position - overlapStart)) *
                  std::sin(t * juce::MathConstants<float>::halfPi);
    }
    return value;
  };
  auto advanceLoopPosition = [](const juce::AudioBuffer<float> &source,
                                juce::int64 &position, bool loop) {
    const int length = source.getNumSamples();
    if (length <= 0) {
      position = 0;
      return;
    }
    if (!loop) {
      if (position < length)
        ++position;
      return;
    }
    position %= length;
    if (position < 0)
      position += length;
    const int overlap = std::min(8192, std::max(1, length / 2));
    if (++position >= length)
      position -= length - overlap;
  };
  for (int sample = 0; sample < buffer.getNumSamples(); ++sample) {
    const int position = static_cast<int>(previewLoopPosition);
    const bool inCrossfade = previewLoops && position >= crossfadeStart;
    const float t = inCrossfade
                        ? static_cast<float>(position - crossfadeStart) /
                              static_cast<float>(crossfade)
                        : 0.0f;
    const float tailGain = std::cos(t * juce::MathConstants<float>::halfPi);
    const float headGain = std::sin(t * juce::MathConstants<float>::halfPi);
    for (int ch = 0; ch < channelsToCopy; ++ch) {
      const int sourceChannel = sourceChannels == 1 ? 0 : ch;
      float value = previewBuffer->getSample(sourceChannel, position);
      if (inCrossfade)
        value = value * tailGain +
                previewBuffer->getSample(sourceChannel,
                                         loopStart + position - crossfadeStart) *
                    headGain;
      if (previewTransitionRemaining > 0 && previousPreviewBuffer &&
          (previousPreviewBuffer->getNumChannels() == 1 ||
           ch < previousPreviewBuffer->getNumChannels())) {
        const int previousSourceChannel =
            previousPreviewBuffer->getNumChannels() == 1 ? 0 : ch;
        const float oldValue = renderLoopSample(*previousPreviewBuffer,
                                                previousPreviewLoopPosition,
                                                previousSourceChannel,
                                                previousPreviewLoops);
        const float handoff = 1.0f - static_cast<float>(previewTransitionRemaining) /
                                           static_cast<float>(previewTransitionTotal);
        value = oldValue * std::cos(handoff * juce::MathConstants<float>::halfPi) +
                value * std::sin(handoff * juce::MathConstants<float>::halfPi);
      }
      buffer.setSample(ch, sample, std::isfinite(value) ? value : 0.0f);
    }
    ++previewLoopPosition;
    if (previewTransitionRemaining > 0 && previousPreviewBuffer &&
        previousPreviewBuffer->getNumSamples() > 0) {
      advanceLoopPosition(*previousPreviewBuffer, previousPreviewLoopPosition,
                          previousPreviewLoops);
      --previewTransitionRemaining;
    }
    if (previewLoopPosition >= loopEnd) {
      if (!previewLoops) {
        // Played once: the rest of the block (already cleared) stays silent.
        previewLoopRange = {};
        previousPreviewBuffer.reset();
        previewTransitionRemaining = 0;
        break;
      }
      previewLoopPosition -= loopLength - crossfade;
    }
  }
}

bool PitchNetEditorRenderer::readFromARARegions(
    juce::AudioBuffer<float> &buffer, juce::int64 timeInSamples,
    int numSamples) {
  buffer.clear();
  bool didRender = false;
  for (auto *region : getPlaybackRegions()) {
    if (!region || !region->getAudioModification())
      continue;

    auto *source = region->getAudioModification()->getAudioSource();
    auto it = readers.find(const_cast<juce::ARAAudioSource *>(source));
    if (it == readers.end() && source)
      it = readers.emplace(const_cast<juce::ARAAudioSource *>(source),
                           std::make_unique<juce::ARAAudioSourceReader>(
                               const_cast<juce::ARAAudioSource *>(source)))
               .first;
    if (it == readers.end())
      continue;

    juce::AudioBuffer<float> regionBuffer(buffer.getNumChannels(), numSamples);
    regionBuffer.clear();
    if (!readPlaybackRegionIntoBlock(region, *it->second, sampleRate,
                                     timeInSamples, regionBuffer))
      continue;

    for (int ch = 0; ch < buffer.getNumChannels(); ++ch)
      buffer.addFrom(ch, 0, regionBuffer, ch, 0, numSamples);
    didRender = true;
  }

  return didRender;
}

bool PitchNetEditorRenderer::processBlock(
    juce::AudioBuffer<float> &buffer, juce::AudioProcessor::Realtime realtime,
    const juce::AudioPlayHead::PositionInfo &posInfo) noexcept {
  juce::ignoreUnused(realtime);

  auto *docCtrl = getDocController();
  if (!docCtrl)
    return true;

  // See PitchNetPlaybackRenderer::processBlock(): the editor renderer reads
  // the same regions and needs the same exclusion during host graph edits.
  const auto processingLock = docCtrl->getProcessingLock();
  if (!processingLock.isLocked())
    return true;

  // Editor-renderer region assignment is allowed while rendering, so the
  // editing lock above does not cover it (see AraAsyncConfigurationCallback).
  // This second try-lock excludes the reader rebuild in configure().
  //
  // Deliberately no buffer.clear() on either early return: the playback
  // renderer has already written this block into the same buffer
  // (processBlockForARA calls it first), and clearing would silence it.
  const auto configLock = asyncConfigCallback.tryLockForRender();
  if (!configLock.isLocked())
    return true;

  auto &previewState = docCtrl->getPreviewState();
  const bool previewRequested = previewState.auditionActive.load() ||
                                previewState.previewedRegion.load() != nullptr;
  // Some ARA hosts momentarily report a playing transport while asking the
  // editor renderer for a stopped-preview block. Honour an explicit preview
  // request in that case; normal transport playback still takes the path
  // below when no preview is active.
  if (!posInfo.getIsPlaying() || previewRequested) {
    auto audition = std::atomic_load(&previewState.auditionBuffer);
    if (previewState.auditionActive.load() && audition) {
      auto *claimedRenderer = previewState.previewClaimedRenderer.load();
      if (claimedRenderer == nullptr) {
        PitchNetEditorRenderer *expected = nullptr;
        previewState.previewClaimedRenderer.compare_exchange_strong(expected,
                                                                     this);
        claimedRenderer = previewState.previewClaimedRenderer.load();
      }
      if (claimedRenderer != this) {
        buffer.clear();
        return true;
      }
      if (audition != lastAuditionBuffer) {
        // Allocated storage is not necessarily rendered audio. Only crossfade
        // from a preview that is still playing, never the initial scratch
        // buffer or a completed/stopped preview.
        const bool hasActivePreview = wasPreviewing && previewBuffer &&
                                      !previewLoopRange.isEmpty();
        previousPreviewBuffer = hasActivePreview ? std::move(previewBuffer)
                                                 : nullptr;
        previousPreviewLoopPosition = hasActivePreview ? previewLoopPosition : 0;
        previousPreviewLoops = previewLoops;
        previewLoops = previewState.auditionLoop.load();
        previewTransitionTotal = 4096;
        previewTransitionRemaining = previousPreviewBuffer ? previewTransitionTotal : 0;
        previewBuffer = audition;
        previewLoopRange = juce::Range<juce::int64>::withStartAndLength(
            0, previewBuffer->getNumSamples());
        previewLoopPosition = previewLoopRange.getStart();
        lastAuditionBuffer = audition;
      }
      writePreviewLoop(buffer);
      if (!std::exchange(wasPreviewing, true))
        buffer.applyGainRamp(0, std::min(50, buffer.getNumSamples()), 0.0f,
                             1.0f);
      return true;
    }
    auto *previewRegion = previewState.previewedRegion.load();
    const auto previewRegionIsAssigned = [&]() {
      if (previewRegion == nullptr)
        return false;

      const auto &assignedRegions = getPlaybackRegions();
      // REAPER can request an editor preview before assigning this renderer a
      // region. The document-level preview selection is authoritative there.
      if (assignedRegions.empty())
        return true;

      for (auto *region : assignedRegions)
        if (region == previewRegion)
          return true;

      return false;
    }();

    if (!previewRegion || !previewRegionIsAssigned) {
      buffer.clear();
      lastPreviewStartTime = -1.0;
      lastPreviewEndTime = -1.0;
      lastPreviewRegion = nullptr;
      previewLoopRange = {};
      previewLoopPosition = 0;
      if (std::exchange(wasPreviewing, false))
        buffer.applyGainRamp(0, std::min(50, buffer.getNumSamples()), 1.0f,
                             0.0f);
      return true;
    }

    auto *claimedRenderer = previewState.previewClaimedRenderer.load();
    if (claimedRenderer != this) {
      if (claimedRenderer != nullptr) {
        buffer.clear();
        return true;
      }

      PitchNetEditorRenderer *expected = nullptr;
      if (!previewState.previewClaimedRenderer.compare_exchange_strong(
              expected, this)) {
        buffer.clear();
        return true;
      }
    }

    const auto previewGeneration =
        previewState.previewGeneration.load(std::memory_order_acquire);
    const auto readerConfig =
        readerConfigGeneration.load(std::memory_order_acquire);
    const double previewStartTime = previewState.previewStartTime.load();
    const double previewEndTime = previewState.previewEndTime.load();

    // Two independent reasons to render, and they must not be merged. An
    // explicit request always renders, even for the span that just played -
    // pressing audition again has to make sound. A reader-configuration change
    // renders only a preview that produced nothing, so readers appearing while
    // a preview is playing cannot restart it.
    //
    // The outcome is recorded from the render itself rather than inferred
    // later: writePreviewOnce() empties previewLoopRange when playback finishes
    // normally, which would make a completed preview indistinguishable from a
    // failed one and retry it on the next reader change.
    const bool explicitRequest = previewGeneration != lastPreviewGeneration;
    const bool spanChanged =
        !juce::approximatelyEqual(previewStartTime, lastPreviewStartTime) ||
        !juce::approximatelyEqual(previewEndTime, lastPreviewEndTime) ||
        previewRegion != lastPreviewRegion;
    const bool retryFailedRender = readerConfig != lastReaderConfigGeneration &&
                                   !lastPreviewRenderProducedAudio;
    lastReaderConfigGeneration = readerConfig;

    if (explicitRequest || spanChanged || retryFailedRender) {
      renderPreviewBuffer(previewRegion, previewStartTime, previewEndTime);
      lastPreviewRenderProducedAudio = !previewLoopRange.isEmpty();
      lastPreviewGeneration = previewGeneration;
      lastPreviewStartTime = previewStartTime;
      lastPreviewEndTime = previewEndTime;
      lastPreviewRegion = previewRegion;
    }

    writePreviewOnce(buffer);
    if (!std::exchange(wasPreviewing, true))
      buffer.applyGainRamp(0, std::min(50, buffer.getNumSamples()), 0.0f,
                           1.0f);
    return true;
  }

  // During host playback the PlaybackRenderer already renders the program into
  // this buffer. The host calls both renderers with the same buffer
  // (processBlockForARA: playbackRenderer->processBlock then
  // editorRenderer->processBlock), so if we render and add the program here as
  // well, the two identical copies sum and the output is +6 dB too loud (for a
  // stereo source each channel doubles, which sounds like L and R were summed).
  // The editor renderer only auditions edits via the preview path above while
  // the transport is stopped; during playback it must contribute nothing.
  lastPreviewStartTime = -1.0;
  lastPreviewEndTime = -1.0;
  lastPreviewRegion = nullptr;
  previewLoopRange = {};
  previewLoopPosition = 0;
  wasPreviewing = false;
  return true;
}

void PitchNetPlaybackRenderer::syncHostLoopState(
    PitchNetDocumentController *docCtrl,
    const juce::AudioPlayHead::PositionInfo &posInfo, bool shouldSyncUi) {
  if (!shouldSyncUi || !docCtrl || !docCtrl->getMainComponent())
    return;

  HostLoopState loopState;
  loopState.enabled = posInfo.getIsLooping();

  if (auto loopPoints = posInfo.getLoopPoints()) {
    if (auto bpm = posInfo.getBpm()) {
      if (*bpm > 0.0) {
        loopState.startSeconds = loopPoints->ppqStart * 60.0 / *bpm;
        loopState.endSeconds = loopPoints->ppqEnd * 60.0 / *bpm;
        loopState.hasRange = loopState.endSeconds > loopState.startSeconds;
      }
    }
  }

  if (hasPreviousLoopState && loopState == previousLoopState)
    return;

  previousLoopState = loopState;
  hasPreviousLoopState = true;
  auto state = hostUiSyncState;
  state->latestLoopStartSeconds.store(loopState.startSeconds);
  state->latestLoopEndSeconds.store(loopState.endSeconds);
  state->latestLoopEnabled.store(loopState.enabled);
  state->latestLoopHasRange.store(loopState.hasRange);

  if (!state->loopPending.exchange(true)) {
    juce::Component::SafePointer<juce::Component> safeMain(
        docCtrl->getMainComponent()->getComponent());
    juce::MessageManager::callAsync([safeMain, state]() {
      state->loopPending.store(false);
      if (auto *view = dynamic_cast<IMainView *>(safeMain.getComponent())) {
        view->updateHostLoopRange(
            state->latestLoopStartSeconds.load(),
            state->latestLoopEndSeconds.load(),
            state->latestLoopEnabled.load(),
            state->latestLoopHasRange.load());
      }
    });
  }
}

// The editor's own processor only learns the host position from its own
// processBlock() playhead. ARA hosts may bind the editor-view role and the
// playback-renderer role to different plug-in instances (LUNA does this), so
// the instance showing the editor can sit idle while the transport moves. The
// renderer always sees the live transport, so it publishes the position to
// the shared editor too - the same way it already publishes play state/loop.
void PitchNetPlaybackRenderer::syncHostPosition(
    PitchNetDocumentController *docCtrl,
    const juce::AudioPlayHead::PositionInfo &posInfo, bool isPlaying,
    int numSamples, bool shouldSyncUi) {
  if (!shouldSyncUi || !docCtrl || !docCtrl->getMainComponent())
    return;

  double seconds = 0.0;
  if (auto t = posInfo.getTimeInSeconds())
    seconds = *t;
  else if (auto s = posInfo.getTimeInSamples()) {
    if (sampleRate <= 0.0)
      return;
    seconds = static_cast<double>(*s) / sampleRate;
  } else
    return;

  // A renderer processes a block before it is heard; report roughly where the
  // audible playhead is rather than the start of the block being rendered.
  if (isPlaying && sampleRate > 0.0)
    seconds -= static_cast<double>(numSamples) / sampleRate;

  const bool changed = lastPostedPositionSeconds < 0.0 ||
                       std::abs(seconds - lastPostedPositionSeconds) > 0.0001;
  samplesSincePositionPost += numSamples;

  // While playing, ~30 updates per second; while stopped, only on a seek.
  const auto playingInterval =
      static_cast<juce::int64>(juce::jmax(1.0, sampleRate / 30.0));
  const bool shouldPost =
      changed && (!isPlaying || samplesSincePositionPost >= playingInterval);
  if (!shouldPost)
    return;

  lastPostedPositionSeconds = seconds;
  samplesSincePositionPost = 0;

  auto state = hostUiSyncState;
  state->latestPositionSeconds.store(seconds);
  if (!state->positionPending.exchange(true)) {
    juce::Component::SafePointer<juce::Component> safeMain(
        docCtrl->getMainComponent()->getComponent());
    juce::MessageManager::callAsync([safeMain, state]() {
      state->positionPending.store(false);
      if (auto *view = dynamic_cast<IMainView *>(safeMain.getComponent()))
        view->updatePlaybackPositionFromRenderer(
            state->latestPositionSeconds.load());
    });
  }
}

//==============================================================================
// PitchNetDocumentController
//==============================================================================

PitchNetDocumentController::~PitchNetDocumentController() {
  mainComponent = nullptr;
  realtimeProcessor.store(nullptr, std::memory_order_release);
  currentAudioSource = nullptr;
  {
    std::lock_guard<std::mutex> ctrlLock(controllerLifetime->mutex);
    controllerLifetime->alive.store(false, std::memory_order_release);
    controllerLifetime->controller = nullptr;
  }
  std::vector<std::shared_ptr<AraProcessorRegistration>> regs;
  {
    const juce::ScopedLock lock(registeredProcessorsLock);
    regs = std::move(registeredProcessors);
    registeredProcessors.clear();
    owningRegistration.reset();
    editorRegistration.reset();
  }
  for (const auto &reg : regs) {
    if (!reg)
      continue;
    std::lock_guard<std::recursive_mutex> lk(reg->lifecycleMutex);
    if (reg->boundController == controllerLifetime)
      reg->boundController.reset();
    if (reg->alive.load(std::memory_order_acquire) && reg->processor != nullptr)
      reg->processor->detachAraDocumentController(this);
  }
  // Final teardown joins directly instead of starting another joiner thread.
  if (analysisState)
    analysisState->cancel.store(true);
  if (analysisThread.joinable())
    analysisThread.join();
  if (analysisJoinerThread.joinable())
    analysisJoinerThread.join();
}

void PitchNetDocumentController::setMainComponent(IMainView *mc,
                                                  bool restorePending) {
  IMainView *previousMain = mainComponent;
  if (mc == nullptr && mainComponent != nullptr) {
    stopAnalysisThread();
    currentAudioSource = nullptr;
  }

  mainComponent = mc;
  if (mainComponent != nullptr) {
    refreshHostMusicalTimeline();
    // A new editor has no chords yet, though the refresh saw no change.
    pushHostChordsToEditor();
  }
  if (mainComponent != nullptr && restorePending && previousMain == nullptr) {
    juce::MemoryBlock pendingCopy;
    bool hasCallback = false;
    {
      const juce::ScopedLock lock(persistenceLock);
      hasCallback = static_cast<bool>(restoreProjectStateCallback);
      if (!hasCallback && pendingRestoredProjectData.getSize() > 0)
        pendingCopy = pendingRestoredProjectData;
    }
    if (!hasCallback && pendingCopy.getSize() > 0) {
      juce::String jsonString(
          juce::CharPointer_UTF8(
              static_cast<const char *>(pendingCopy.getData())),
          pendingCopy.getSize());
      mainComponent->restoreProjectJson(jsonString);
    }
  }
  drainPendingDescriptorRefreshes();
}

void PitchNetDocumentController::setPersistenceCallbacks(
    std::function<bool(juce::MemoryBlock &)> serializeProjectState,
    std::function<bool(const void *, size_t)> restoreProjectState) {
  std::function<bool(const void *, size_t)> restoreCopy;
  juce::MemoryBlock pendingCopy;
  std::uint64_t pendingSerial = 0;
  std::shared_ptr<AraProcessorRegistration> ownerReg;
  {
    const juce::ScopedLock lock(registeredProcessorsLock);
    ownerReg = owningRegistration;
  }
  bool ownerIsStub = false;
  if (ownerReg) {
    std::lock_guard<std::recursive_mutex> lk(ownerReg->lifecycleMutex);
    if (ownerReg->alive.load(std::memory_order_acquire) &&
        ownerReg->processor != nullptr) {
      ownerIsStub = isPlaybackOnlyStubRank(
          processorOwnershipRank(ownerReg->processor));
    }
  }
  {
    const juce::ScopedLock lock(persistenceLock);
    serializeProjectStateCallback = std::move(serializeProjectState);
    restoreProjectStateCallback = std::move(restoreProjectState);
    if (!ownerIsStub && restoreProjectStateCallback &&
        pendingRestoredProjectData.getSize() > 0) {
      restoreCopy = restoreProjectStateCallback;
      pendingCopy = pendingRestoredProjectData;
      pendingSerial = pendingRestoredProjectSerial;
    }
  }
  if (restoreCopy && pendingCopy.getSize() > 0) {
    if (restoreCopy(pendingCopy.getData(), pendingCopy.getSize())) {
      const juce::ScopedLock lock(persistenceLock);
      if (pendingRestoredProjectSerial == pendingSerial)
        pendingRestoredProjectData.setSize(0);
    }
  }
}

void PitchNetDocumentController::restoreAraRegionProjectOrPend(
    const juce::String &regionKey, const void *data, size_t sizeInBytes) {
  if (regionKey.isEmpty() || data == nullptr || sizeInBytes == 0)
    return;

  std::shared_ptr<AraProcessorRegistration> target =
      findRegistrationOwningModification(regionKey, /*requireNonStub=*/true);
  if (!target) {
    size_t count = 0;
    {
      const juce::ScopedLock lock(registeredProcessorsLock);
      count = registeredProcessors.size();
    }
    if (count <= 1) {
      auto candidate = getRegionCanvasRegistration();
      if (candidate) {
        std::lock_guard<std::recursive_mutex> lk(candidate->lifecycleMutex);
        if (candidate->alive.load(std::memory_order_acquire) &&
            candidate->processor != nullptr &&
            !isPlaybackOnlyStubRank(processorOwnershipRank(candidate->processor)))
          target = candidate;
      }
    }
  }

  if (target) {
    std::lock_guard<std::recursive_mutex> lk(target->lifecycleMutex);
    if (target->alive.load(std::memory_order_acquire) &&
        target->processor != nullptr) {
      target->processor->restoreAraRegionProject(regionKey, data, sizeInBytes);
      return;
    }
  }

  const juce::ScopedLock lock(persistenceLock);
  for (auto &pending : pendingRestoredRegionProjects) {
    if (pending.regionKey == regionKey) {
      pending.data.replaceAll(data, sizeInBytes);
      return;
    }
  }
  juce::MemoryBlock copy(data, sizeInBytes);
  pendingRestoredRegionProjects.push_back({regionKey, std::move(copy)});
}

void PitchNetDocumentController::flushPendingAraRegionProjects() {
  std::vector<PendingAraRegionProject> pendingItems;
  {
    const juce::ScopedLock lock(persistenceLock);
    if (pendingRestoredRegionProjects.empty())
      return;
    pendingItems = std::move(pendingRestoredRegionProjects);
    pendingRestoredRegionProjects.clear();
  }

  std::vector<PendingAraRegionProject> remaining;
  size_t procCount = 0;
  {
    const juce::ScopedLock lock(registeredProcessorsLock);
    procCount = registeredProcessors.size();
  }

  for (auto &pending : pendingItems) {
    std::shared_ptr<AraProcessorRegistration> target =
        findRegistrationOwningModification(pending.regionKey,
                                           /*requireNonStub=*/true);
    if (!target && procCount <= 1) {
      auto candidate = getRegionCanvasRegistration();
      if (candidate) {
        std::lock_guard<std::recursive_mutex> lk(candidate->lifecycleMutex);
        if (candidate->alive.load(std::memory_order_acquire) &&
            candidate->processor != nullptr &&
            !isPlaybackOnlyStubRank(processorOwnershipRank(candidate->processor)))
          target = candidate;
      }
    }

    bool restored = false;
    if (target) {
      std::lock_guard<std::recursive_mutex> lk(target->lifecycleMutex);
      if (target->alive.load(std::memory_order_acquire) &&
          target->processor != nullptr) {
        target->processor->restoreAraRegionProject(pending.regionKey,
                                                   pending.data.getData(),
                                                   pending.data.getSize());
        restored = true;
      }
    }
    if (!restored)
      remaining.push_back(std::move(pending));
  }

  if (!remaining.empty()) {
    const juce::ScopedLock lock(persistenceLock);
    for (auto &item : remaining) {
      const bool hasNewer = std::any_of(
          pendingRestoredRegionProjects.begin(),
          pendingRestoredRegionProjects.end(),
          [&item](const PendingAraRegionProject &existing) {
            return existing.regionKey == item.regionKey;
          });
      if (!hasNewer)
        pendingRestoredRegionProjects.push_back(std::move(item));
    }
  }
}

RealtimePitchProcessor *PitchNetDocumentController::getRealtimeProcessor() {
  // Prefer the live (editor/processor) realtime processor, but ONLY when it is
  // actually ready. Headless — before any editor has bound its project — the
  // processor's realtime processor is attached but not ready, because the
  // restored project landed in documentProjectSnapshot. Returning the not-ready
  // processor here would force the playback renderer into its raw-ARA-source
  // fallback, so headless playback would lose all edits and differ from what
  // the editor shows. In that case use the document's own realtime processor,
  // which is restored from the saved project and prepared at the host rate.
  auto *live = realtimeProcessor.load(std::memory_order_acquire);
  if (live != nullptr && live->isReady())
    return live;
  {
    const juce::ScopedLock lock(persistenceLock);
    if (documentProjectSnapshot != nullptr)
      return &documentRealtimeProcessor;
  }
  return live;
}

std::vector<std::shared_ptr<AraProcessorRegistration>>
PitchNetDocumentController::snapshotRegisteredProcessors() const {
  const juce::ScopedLock lock(registeredProcessorsLock);
  return registeredProcessors;
}

void PitchNetDocumentController::registerProcessor(
    const std::shared_ptr<AraProcessorRegistration> &reg) {
  if (!reg)
    return;
  const juce::ScopedLock lock(registeredProcessorsLock);
  if (std::find(registeredProcessors.begin(), registeredProcessors.end(),
                reg) == registeredProcessors.end())
    registeredProcessors.push_back(reg);
}

void PitchNetDocumentController::unregisterProcessor(
    const std::shared_ptr<AraProcessorRegistration> &reg) {
  if (!reg)
    return;
  const juce::ScopedLock lock(registeredProcessorsLock);
  registeredProcessors.erase(
      std::remove(registeredProcessors.begin(), registeredProcessors.end(),
                  reg),
      registeredProcessors.end());
  if (owningRegistration == reg)
    owningRegistration.reset();
  if (editorRegistration == reg)
    editorRegistration.reset();
}

void PitchNetDocumentController::drainPendingDescriptorRefreshes() {
  if (!descriptorRefreshRequested.exchange(false, std::memory_order_acq_rel))
    return;
  const auto regs = snapshotRegisteredProcessors();
  for (const auto &reg : regs) {
    if (!reg)
      continue;
    std::lock_guard<std::recursive_mutex> lk(reg->lifecycleMutex);
    if (reg->alive.load(std::memory_order_acquire) && reg->processor != nullptr)
      reg->processor->refreshIpcDescriptorAsync();
  }
}

int PitchNetDocumentController::processorOwnershipRank(
    const PitchNetAudioProcessor *processor) noexcept {
  if (processor == nullptr)
    return -1;
  int rank = 0;
  if (processor->hasEditorOpenAtomic())
    rank += 100;
  if (processor->isEditorView() || processor->isEditorRenderer())
    rank += 20;
  if (processor->hasHydratedProjectAtomic())
    rank += 10;
  if (processor->isPlaybackRenderer())
    rank += 1;
  return rank;
}

bool PitchNetDocumentController::processorOwnsRegionOrSequence(
    const PitchNetAudioProcessor *processor,
    const juce::ARAPlaybackRegion *region) const {
  if (processor == nullptr || region == nullptr)
    return false;
  auto *targetSeq = region->getRegionSequence();
  if (auto *pr = processor->getPlaybackRenderer()) {
    for (auto *r : pr->getPlaybackRegions<juce::ARAPlaybackRegion>()) {
      if (r == region)
        return true;
      if (targetSeq != nullptr && r != nullptr &&
          r->getRegionSequence() == targetSeq)
        return true;
    }
  }
  if (auto *er = processor->getEditorRenderer()) {
    for (auto *r : er->getPlaybackRegions<juce::ARAPlaybackRegion>()) {
      if (r == region)
        return true;
      if (targetSeq != nullptr && r != nullptr &&
          r->getRegionSequence() == targetSeq)
        return true;
    }
    if (targetSeq != nullptr) {
      for (auto *seq : er->getRegionSequences<juce::ARARegionSequence>())
        if (seq == targetSeq)
          return true;
    }
  }
  return false;
}

std::shared_ptr<AraProcessorRegistration>
PitchNetDocumentController::findRegistrationOwningModification(
    const juce::String &liveKey, bool requireNonStub) const {
  if (liveKey.isEmpty())
    return nullptr;

  if (auto cached = findRegistrationForModificationKey(liveKey)) {
    if (!requireNonStub)
      return cached;
    std::lock_guard<std::recursive_mutex> lk(cached->lifecycleMutex);
    if (cached->alive.load(std::memory_order_acquire) &&
        cached->processor != nullptr &&
        !isPlaybackOnlyStubRank(processorOwnershipRank(cached->processor)))
      return cached;
  }

  const auto regs = snapshotRegisteredProcessors();
  std::shared_ptr<AraProcessorRegistration> best;
  int bestRank = -1;
  for (const auto &reg : regs) {
    if (!reg)
      continue;
    std::lock_guard<std::recursive_mutex> lk(reg->lifecycleMutex);
    auto *p = reg->processor;
    if (!reg->alive.load(std::memory_order_acquire) || p == nullptr)
      continue;
    const int rank = processorOwnershipRank(p);
    if (requireNonStub && isPlaybackOnlyStubRank(rank))
      continue;
    bool owns = false;
    if (auto *pr = p->getPlaybackRenderer()) {
      for (auto *r : pr->getPlaybackRegions<juce::ARAPlaybackRegion>())
        if (r != nullptr && pitchnetRegionKey(*r) == liveKey) {
          owns = true;
          break;
        }
    }
    if (!owns) {
      if (auto *er = p->getEditorRenderer()) {
        for (auto *r : er->getPlaybackRegions<juce::ARAPlaybackRegion>())
          if (r != nullptr && pitchnetRegionKey(*r) == liveKey) {
            owns = true;
            break;
          }
        if (!owns) {
          for (auto *seq : er->getRegionSequences<juce::ARARegionSequence>()) {
            if (seq == nullptr)
              continue;
            for (auto *r : seq->getPlaybackRegions<juce::ARAPlaybackRegion>())
              if (r != nullptr && pitchnetRegionKey(*r) == liveKey) {
                owns = true;
                break;
              }
            if (owns)
              break;
          }
        }
      }
    }
    if (!owns)
      continue;
    if (!best || rank > bestRank) {
      best = reg;
      bestRank = rank;
    }
  }
  return best;
}

void PitchNetDocumentController::setOwningProcessor(
    const std::shared_ptr<AraProcessorRegistration> &reg) {
  if (!reg) {
    {
      const juce::ScopedLock lock(registeredProcessorsLock);
      owningRegistration.reset();
    }
    setRealtimeProcessor(nullptr);
    setPersistenceCallbacks(nullptr, nullptr);
    return;
  }

  int incomingRank = -1;
  {
    std::lock_guard<std::recursive_mutex> lk(reg->lifecycleMutex);
    if (reg->alive.load(std::memory_order_acquire) && reg->processor != nullptr)
      incomingRank = processorOwnershipRank(reg->processor);
  }

  std::shared_ptr<AraProcessorRegistration> currentOwner;
  {
    const juce::ScopedLock lock(registeredProcessorsLock);
    if (std::find(registeredProcessors.begin(), registeredProcessors.end(),
                  reg) == registeredProcessors.end())
      registeredProcessors.push_back(reg);
    currentOwner = owningRegistration;
  }

  int currentRank = -1;
  if (currentOwner && currentOwner != reg) {
    std::lock_guard<std::recursive_mutex> lk(currentOwner->lifecycleMutex);
    if (currentOwner->alive.load(std::memory_order_acquire) &&
        currentOwner->processor != nullptr)
      currentRank = processorOwnershipRank(currentOwner->processor);
  }

  bool becameOwner = false;
  {
    const juce::ScopedLock lock(registeredProcessorsLock);
    if (!owningRegistration || owningRegistration == reg ||
        (owningRegistration == currentOwner && incomingRank > currentRank)) {
      owningRegistration = reg;
      becameOwner = true;
    }
  }
  if (becameOwner) {
    ensureHeadlessPlaybackBinding();
    flushPendingAraRegionProjects();
  }
}

void PitchNetDocumentController::releaseOwningProcessor(
    const std::shared_ptr<AraProcessorRegistration> &reg) {
  if (!reg)
    return;

  std::vector<std::shared_ptr<AraProcessorRegistration>> candidates;
  {
    const juce::ScopedLock lock(registeredProcessorsLock);
    if (owningRegistration == reg) {
      owningRegistration.reset();
    } else if (owningRegistration != nullptr) {
      return;
    }
    candidates = registeredProcessors;
  }

  std::shared_ptr<AraProcessorRegistration> replacement;
  int bestRank = -1;
  for (const auto &candidate : candidates) {
    if (!candidate || candidate == reg)
      continue;
    std::lock_guard<std::recursive_mutex> lk(candidate->lifecycleMutex);
    if (!candidate->alive.load(std::memory_order_acquire) ||
        candidate->processor == nullptr)
      continue;
    const int rank = processorOwnershipRank(candidate->processor);
    if (isPlaybackOnlyStubRank(rank))
      continue;
    if (!replacement || rank > bestRank) {
      replacement = candidate;
      bestRank = rank;
    }
  }

  bool shouldClear = false;
  {
    const juce::ScopedLock lock(registeredProcessorsLock);
    if (!owningRegistration) {
      if (replacement && replacement->alive.load(std::memory_order_acquire))
        owningRegistration = replacement;
      else
        replacement.reset();
      shouldClear = !replacement;
    }
  }

  if (replacement) {
    ensureHeadlessPlaybackBinding();
    return;
  }
  if (shouldClear) {
    setRealtimeProcessor(nullptr);
    setPersistenceCallbacks(nullptr, nullptr);
  }
}

void PitchNetDocumentController::setEditorProcessor(
    PitchNetAudioProcessor *processor) {
  if (processor == nullptr)
    return;
  const auto reg = processor->getAraRegistration();
  if (!reg)
    return;
  {
    const juce::ScopedLock lock(registeredProcessorsLock);
    if (std::find(registeredProcessors.begin(), registeredProcessors.end(),
                  reg) == registeredProcessors.end())
      registeredProcessors.push_back(reg);
    editorRegistration = reg;
  }
  flushPendingAraRegionProjects();
}

void PitchNetDocumentController::releaseEditorProcessor(
    PitchNetAudioProcessor *processor) {
  if (processor == nullptr)
    return;
  releaseEditorProcessor(processor->getAraRegistration());
}

void PitchNetDocumentController::releaseEditorProcessor(
    const std::shared_ptr<AraProcessorRegistration> &reg) {
  if (!reg)
    return;
  std::vector<std::shared_ptr<AraProcessorRegistration>> candidates;
  {
    const juce::ScopedLock lock(registeredProcessorsLock);
    if (editorRegistration == reg)
      editorRegistration.reset();
    if (editorRegistration)
      return;
    candidates = registeredProcessors;
  }
  std::shared_ptr<AraProcessorRegistration> replacement;
  for (const auto &candidate : candidates) {
    if (!candidate || candidate == reg)
      continue;
    std::lock_guard<std::recursive_mutex> lk(candidate->lifecycleMutex);
    if (candidate->alive.load(std::memory_order_acquire) &&
        candidate->processor != nullptr &&
        candidate->processor->hasEditorOpenAtomic()) {
      replacement = candidate;
      break;
    }
  }
  if (replacement) {
    const juce::ScopedLock lock(registeredProcessorsLock);
    if (!editorRegistration &&
        replacement->alive.load(std::memory_order_acquire))
      editorRegistration = replacement;
  }
}

std::shared_ptr<AraProcessorRegistration>
PitchNetDocumentController::getEditorRegistration() const {
  const juce::ScopedLock lock(registeredProcessorsLock);
  return editorRegistration;
}

std::shared_ptr<AraProcessorRegistration>
PitchNetDocumentController::getRegionCanvasRegistration() const {
  std::shared_ptr<AraProcessorRegistration> ed;
  std::shared_ptr<AraProcessorRegistration> own;
  {
    const juce::ScopedLock lock(registeredProcessorsLock);
    ed = editorRegistration;
    own = owningRegistration;
  }
  if (ed) {
    std::lock_guard<std::recursive_mutex> lk(ed->lifecycleMutex);
    if (ed->alive.load(std::memory_order_acquire) && ed->processor != nullptr &&
        ed->processor->hasEditorOpenAtomic())
      return ed;
  }
  return own;
}

std::shared_ptr<AraProcessorRegistration>
PitchNetDocumentController::findRegistrationForModificationKey(
    const juce::String &liveKey) const {
  if (liveKey.isEmpty())
    return nullptr;

  const auto regs = snapshotRegisteredProcessors();
  std::shared_ptr<AraProcessorRegistration> best;
  std::uint64_t bestEpoch = 0;
  int bestHydrated = -1;
  int bestTie = -1;
  for (const auto &reg : regs) {
    if (!reg)
      continue;
    std::lock_guard<std::recursive_mutex> lk(reg->lifecycleMutex);
    auto *p = reg->processor;
    if (!reg->alive.load(std::memory_order_acquire) || p == nullptr)
      continue;
    const bool isActiveKey = (p->getActiveAraRegionKey() == liveKey);
    const bool hasProj = p->hasAraRegionProject(liveKey);
    if (!isActiveKey && !hasProj)
      continue;
    const auto epoch = p->getAraRegionEditEpoch(liveKey);
    const int hydrated =
        !p->araRegionProjectNeedsSourceHydration(liveKey) ? 1 : 0;
    const int tie = (p->hasEditorOpenAtomic() ? 2 : 0) + (isActiveKey ? 1 : 0);
    if (!best || epoch > bestEpoch ||
        (epoch == bestEpoch && hydrated > bestHydrated) ||
        (epoch == bestEpoch && hydrated == bestHydrated && tie > bestTie)) {
      best = reg;
      bestEpoch = epoch;
      bestHydrated = hydrated;
      bestTie = tie;
    }
  }
  return best;
}

std::shared_ptr<AraProcessorRegistration>
PitchNetDocumentController::findRegistrationForRegion(
    const juce::ARAPlaybackRegion *region) const {
  size_t regCount = 0;
  {
    const juce::ScopedLock lock(registeredProcessorsLock);
    regCount = registeredProcessors.size();
  }
  if (region != nullptr) {
    const auto liveKey = pitchnetRegionKey(*region);
    const auto regs = snapshotRegisteredProcessors();
    std::shared_ptr<AraProcessorRegistration> bestOwner;
    std::uint64_t bestOwnerEpoch = 0;
    int bestOwnerRank = -1;
    for (const auto &reg : regs) {
      if (!reg)
        continue;
      std::lock_guard<std::recursive_mutex> lk(reg->lifecycleMutex);
      auto *p = reg->processor;
      if (!reg->alive.load(std::memory_order_acquire) || p == nullptr ||
          !processorOwnsRegionOrSequence(p, region))
        continue;
      const auto epoch =
          liveKey.isNotEmpty() ? p->getAraRegionEditEpoch(liveKey) : 0;
      const int rank =
          processorOwnershipRank(p) +
          ((liveKey.isNotEmpty() && p->hasAraRegionProject(liveKey) &&
            !p->araRegionProjectNeedsSourceHydration(liveKey))
               ? 50
               : 0);
      if (!bestOwner || epoch > bestOwnerEpoch ||
          (epoch == bestOwnerEpoch && rank > bestOwnerRank)) {
        bestOwner = reg;
        bestOwnerEpoch = epoch;
        bestOwnerRank = rank;
      }
    }
    if (bestOwner)
      return bestOwner;
    if (auto reg = findRegistrationForModificationKey(liveKey))
      return reg;
  }
  const bool multiSequence =
      currentDocument != nullptr &&
      currentDocument->getRegionSequences<juce::ARARegionSequence>().size() > 1;
  if (regCount > 1 || multiSequence)
    return nullptr;
  return getRegionCanvasRegistration();
}

void PitchNetDocumentController::ensureHeadlessPlaybackBinding() {
  std::shared_ptr<AraProcessorRegistration> owner;
  {
    const juce::ScopedLock lock(registeredProcessorsLock);
    owner = owningRegistration;
  }
  if (!owner)
    return;

  {
    std::lock_guard<std::recursive_mutex> lk(owner->lifecycleMutex);
    if (!owner->alive.load(std::memory_order_acquire) ||
        owner->processor == nullptr)
      return;
    setRealtimeProcessor(&owner->processor->getRealtimeProcessor());
  }

  setPersistenceCallbacks(
      [owner](juce::MemoryBlock &destData) {
        std::lock_guard<std::recursive_mutex> lk(owner->lifecycleMutex);
        if (!owner->alive.load(std::memory_order_acquire) ||
            owner->processor == nullptr)
          return false;
        return owner->processor->serializePersistentProjectState(destData, true);
      },
      [owner](const void *data, size_t sizeInBytes) {
        std::lock_guard<std::recursive_mutex> lk(owner->lifecycleMutex);
        if (!owner->alive.load(std::memory_order_acquire) ||
            owner->processor == nullptr)
          return false;
        return owner->processor->restorePersistentProjectState(data, sizeInBytes);
      });
}

bool PitchNetDocumentController::restoreProjectStateToDocument(
    const void *data, size_t sizeInBytes) {
  if (!data || sizeInBytes == 0)
    return false;

  auto restoredProject = std::make_unique<Project>();
  if (ProjectSerializer::fromBinaryArchive(*restoredProject, data,
                                           sizeInBytes)) {
    juce::AudioBuffer<float> bufCopy;
    bufCopy.makeCopyOf(restoredProject->getPlaybackBuffer());
    const int sr = restoredProject->getAudioData().sampleRate;
    {
      const juce::ScopedLock lock(persistenceLock);
      documentProjectSnapshot = std::move(restoredProject);
    }
    documentRealtimeProcessor.setAudioSnapshot(bufCopy, sr);
    return true;
  }

  juce::String projectJson(
      juce::CharPointer_UTF8(static_cast<const char *>(data)), sizeInBytes);
  auto parsed = juce::JSON::parse(projectJson);
  if (!parsed.isObject() ||
      !ProjectSerializer::fromJson(*restoredProject, parsed))
    return false;

  juce::AudioBuffer<float> bufCopy;
  bufCopy.makeCopyOf(restoredProject->getPlaybackBuffer());
  const int sr = restoredProject->getAudioData().sampleRate;
  {
    const juce::ScopedLock lock(persistenceLock);
    documentProjectSnapshot = std::move(restoredProject);
  }
  documentRealtimeProcessor.setAudioSnapshot(bufCopy, sr);
  return true;
}

bool PitchNetDocumentController::serializeDocumentProjectState(
    juce::MemoryBlock &destData) const {
  destData.setSize(0);
  const juce::ScopedLock lock(persistenceLock);
  if (!documentProjectSnapshot)
    return false;
  // An ARA document archive can always recover immutable audio from the host.
  // Edited playback is persisted separately as ProcessedRegionData, so storing
  // either project waveform or the source-derived mel here only duplicates the
  // largest payloads in the DAW project.
  return ProjectSerializer::toBinaryArchive(
      *documentProjectSnapshot, destData,
      ProjectSerializer::BinaryArchiveMode::hostBackedARA);
}

void PitchNetDocumentController::prepareDocumentPlayback(double sampleRate,
                                                         int maxBlockSize) {
  documentRealtimeProcessor.prepareToPlay(sampleRate, maxBlockSize);
  juce::AudioBuffer<float> bufCopy;
  int sr = 0;
  {
    const juce::ScopedLock lock(persistenceLock);
    if (documentProjectSnapshot) {
      bufCopy.makeCopyOf(documentProjectSnapshot->getPlaybackBuffer());
      sr = documentProjectSnapshot->getAudioData().sampleRate;
    }
  }
  if (bufCopy.getNumSamples() > 0 && sr > 0)
    documentRealtimeProcessor.setAudioSnapshot(bufCopy, sr);
}

void PitchNetDocumentController::setDocumentProjectSnapshot(
    const Project &project, bool notifyHost) {
  juce::AudioBuffer<float> bufCopy;
  bufCopy.makeCopyOf(project.getPlaybackBuffer());
  const int sr = project.getAudioData().sampleRate;
  {
    const juce::ScopedLock lock(persistenceLock);
    documentProjectSnapshot = std::make_unique<Project>(project);
  }
  documentRealtimeProcessor.setAudioSnapshot(bufCopy, sr);
  if (notifyHost)
    notifyAudioModificationContentChanged(true);
}

void PitchNetDocumentController::notifyAudioModificationContentChanged(
    bool notifyHost) {
  auto notifyModification = [notifyHost](juce::ARAAudioModification *mod) {
    if (!mod)
      return;
    mod->notifyContentChanged(
        juce::ARAContentUpdateScopes::samplesAreAffected(), notifyHost);
    for (auto *region : mod->getPlaybackRegions())
      if (region)
        region->notifyContentChanged(
            juce::ARAContentUpdateScopes::samplesAreAffected(), notifyHost);
  };

  if (currentDocument) {
    for (auto *source : currentDocument->getAudioSources<juce::ARAAudioSource>()) {
      if (!source)
        continue;
      for (auto *modification : source->getAudioModifications()) {
        if (!modification)
          continue;

        bool belongsToCurrentSequence = currentRegionSequence == nullptr;
        for (auto *region : modification->getPlaybackRegions()) {
          if (region && region->getRegionSequence() == currentRegionSequence) {
            belongsToCurrentSequence = true;
            break;
          }
        }

        if (belongsToCurrentSequence)
          notifyModification(modification);
      }
    }
    return;
  }

  if (currentPlaybackRegion)
    notifyModification(currentPlaybackRegion->getAudioModification());
}

void PitchNetDocumentController::stopAnalysisThread() {
  if (analysisState)
    analysisState->cancel.store(true);
  if (analysisThread.joinable()) {
    if (analysisJoinerThread.joinable())
      analysisJoinerThread.join();
    auto old = std::move(analysisThread);
    analysisJoinerThread = std::thread([t = std::move(old)]() mutable {
      if (t.joinable())
        t.join();
    });
  }
}
void PitchNetDocumentController::clearMainComponentHostAudio() {
  if (!mainComponent)
    return;

  stopAnalysisThread();
  currentAudioSource = nullptr;
  currentPlaybackRegions.clear();

  juce::Component::SafePointer<juce::Component> safeMain(
      mainComponent->getComponent());
  juce::MessageManager::callAsync([safeMain]() {
    if (auto *view = dynamic_cast<IMainView *>(safeMain.getComponent()))
      view->clearHostAudio();
  });
}

void PitchNetDocumentController::clearStaleRegionSequenceFilter(
    juce::ARADocument *document) {
  if (!document)
    return;

  if (!currentPlaybackRegions.empty()) {
    std::vector<juce::ARAPlaybackRegion *> liveRegions;
    for (auto *source : document->getAudioSources<juce::ARAAudioSource>()) {
      if (!source)
        continue;
      for (auto *modification : source->getAudioModifications()) {
        if (!modification)
          continue;
        for (auto *region : modification->getPlaybackRegions()) {
          if (std::find(currentPlaybackRegions.begin(),
                        currentPlaybackRegions.end(),
                        region) != currentPlaybackRegions.end())
            liveRegions.push_back(region);
        }
      }
    }

    currentPlaybackRegions = std::move(liveRegions);
    if (currentPlaybackRegions.empty())
      currentPlaybackRegion = nullptr;
  }

  if (!currentRegionSequence)
    return;

  for (auto *regionSequence :
       document->getRegionSequences<juce::ARARegionSequence>()) {
    if (regionSequence == currentRegionSequence)
      return;
  }

  // Pro Tools can keep the document controller alive while replacing the ARA
  // model objects during plugin unload/reload. If we keep filtering by the old
  // sequence pointer, every restored region is ignored.
  currentRegionSequence = nullptr;
  currentPlaybackRegion = nullptr;
}

bool PitchNetDocumentController::shouldProcessPlaybackRegion(
    juce::ARAPlaybackRegion *region) const {
  if (!region)
    return false;

  // The editor selection is more recent and more specific than the renderer's
  // cached region list. Some hosts do not rebuild that list when selection
  // moves between already-existing regions, so rejecting currentPlaybackRegion
  // here drops its subsequent position updates until the editor is reopened.
  if (region == currentPlaybackRegion)
    return true;

  if (!currentPlaybackRegions.empty())
    return std::find(currentPlaybackRegions.begin(),
                     currentPlaybackRegions.end(),
                     region) != currentPlaybackRegions.end();

  return !currentRegionSequence ||
         region->getRegionSequence() == currentRegionSequence;
}

void PitchNetDocumentController::didAddAudioSourceToDocument(
    juce::ARADocument *document, juce::ARAAudioSource *audioSource) {
  currentDocument = document;
  currentAudioSource = audioSource;
}

bool PitchNetDocumentController::processExistingAudioSources(
    juce::ARADocument *document) {
  if (!document)
    return false;

  clearStaleRegionSequenceFilter(document);

  currentDocument = document;
  bool hasSource = false;
  currentPlaybackRegion = nullptr;
  currentPlaybackRegions.clear();
  for (auto *source : document->getAudioSources<juce::ARAAudioSource>()) {
    if (!source || source->getSampleCount() <= 0 ||
        source->getChannelCount() <= 0 || source->getSampleRate() <= 0.0)
      continue;

    if (!hasSource) {
      hasSource = true;
      currentAudioSource = source;
    }
    for (auto *modification : source->getAudioModifications()) {
      if (!modification || currentPlaybackRegion)
        continue;
      for (auto *region : modification->getPlaybackRegions()) {
        if (!shouldProcessPlaybackRegion(region))
          continue;
        currentPlaybackRegion = region;
        if (!currentRegionSequence)
          currentRegionSequence = region->getRegionSequence();
        break;
      }
    }
  }

  // A valid source alone is not enough to initialise a region-based editor.
  // Some hosts (notably Studio One Event FX) expose the source before a usable
  // playback region is found and do not send an initial selection callback.
  return currentPlaybackRegion != nullptr;
}

bool PitchNetDocumentController::processPlaybackRegions(
    const std::vector<juce::ARAPlaybackRegion *> &playbackRegions,
    double projectSampleRate) {
  ensureHeadlessPlaybackBinding();

  auto *firstRegion = playbackRegions.empty() ? nullptr : playbackRegions.front();
  if (!firstRegion || !firstRegion->getAudioModification())
    return false;

  currentPlaybackRegion = firstRegion;
  currentPlaybackRegions = playbackRegions;
  analysisTimelineSampleRate = projectSampleRate > 0.0 ? projectSampleRate
                                                       : 0.0;
  currentRegionSequence = firstRegion->getRegionSequence();
  currentAudioSource = firstRegion->getAudioModification()->getAudioSource();
  currentDocument = currentAudioSource ? currentAudioSource->getDocument()
                                       : nullptr;
  if (!currentDocument)
    return false;

  return true;
}

void PitchNetDocumentController::willRemoveAudioSourceFromDocument(
    juce::ARADocument *document, juce::ARAAudioSource *audioSource) {
  if (!document || !audioSource)
    return;
  if (audioSource == currentAudioSource)
    currentAudioSource = nullptr;
  currentPlaybackRegions.erase(
      std::remove_if(currentPlaybackRegions.begin(),
                     currentPlaybackRegions.end(),
                     [audioSource](auto *region) {
                       auto *modification =
                           region ? region->getAudioModification() : nullptr;
                       return modification &&
                              modification->getAudioSource() == audioSource;
                     }),
      currentPlaybackRegions.end());
}

void PitchNetDocumentController::didEnableAudioSourceSamplesAccess(
    juce::ARAAudioSource *audioSource, bool enable) {
  // The analysis path reads the ARA source samples directly. On unload/reload
  // (e.g. removing and re-inserting the plugin), the host re-creates the audio
  // sources with sample access DISABLED and only enables it afterwards. Any
  // analysis kicked off before that point read silence and produced nothing.
  // When samples become readable, retry only the currently selected region.
  // Saved/restored region projects should be used as-is; we do not rebuild the
  // whole document just because the host toggled sample access.
  if (!enable || !audioSource)
    return;

  auto *document = audioSource->getDocument();
  if (!document)
    document = currentDocument;
  if (!document)
    return;

  clearStaleRegionSequenceFilter(document);
  currentAudioSource = audioSource;
  currentDocument = document;

  drainPendingDescriptorRefreshes();
  flushPendingAraRegionProjects();

  bool notifiedAny = false;
  auto regs = snapshotRegisteredProcessors();
  for (const auto &reg : regs) {
    if (!reg)
      continue;
    std::lock_guard<std::recursive_mutex> lk(reg->lifecycleMutex);
    auto *processor = reg->processor;
    if (!reg->alive.load(std::memory_order_acquire) || processor == nullptr ||
        processor->getMainComponent() == nullptr)
      continue;
    const auto activeKey = processor->getActiveAraRegionKey();
    if (activeKey.isEmpty())
      continue;
    for (auto *modification : audioSource->getAudioModifications()) {
      if (modification == nullptr)
        continue;
      if (pitchnetModificationKey(*modification) != activeKey)
        continue;
      for (auto *region : modification->getPlaybackRegions<juce::ARAPlaybackRegion>()) {
        if (region != nullptr) {
          requestRegionCanvasAnalysis(region, processor);
          notifiedAny = true;
          break;
        }
      }
      break;
    }
  }

  if (!notifiedAny && currentPlaybackRegion) {
    if (auto *modification = currentPlaybackRegion->getAudioModification();
        modification != nullptr &&
        modification->getAudioSource() == audioSource) {
      if (auto ownerReg = findRegistrationForRegion(currentPlaybackRegion)) {
        std::lock_guard<std::recursive_mutex> lk(ownerReg->lifecycleMutex);
        if (ownerReg->alive.load(std::memory_order_acquire) &&
            ownerReg->processor != nullptr &&
            processorOwnsRegionOrSequence(ownerReg->processor, currentPlaybackRegion))
          requestRegionCanvasAnalysis(currentPlaybackRegion, ownerReg->processor);
      }
    }
  }
}

bool PitchNetDocumentController::requestRegionCanvasAnalysis(
    juce::ARAPlaybackRegion *region,
    PitchNetAudioProcessor *targetProcessor) {
  if (hostEditing)
    return false;
  std::shared_ptr<AraProcessorRegistration> ownerReg;
  std::unique_lock<std::recursive_mutex> ownerLock;
  if (targetProcessor == nullptr) {
    ownerReg = findRegistrationForRegion(region);
    if (ownerReg)
      ownerLock = std::unique_lock<std::recursive_mutex>(ownerReg->lifecycleMutex);
  }
  auto *processor = targetProcessor != nullptr
                        ? targetProcessor
                        : ((ownerReg &&
                            ownerReg->alive.load(std::memory_order_acquire))
                               ? ownerReg->processor
                               : nullptr);
  if (region == nullptr || processor == nullptr ||
      processor->isAraCanvasWorkerRunning())
    return false;

  auto *modification = region->getAudioModification();
  auto *source = modification ? modification->getAudioSource() : nullptr;
  if (source == nullptr || !source->isSampleAccessEnabled() ||
      source->getSampleRate() <= 0.0)
    return false; // Samples not ready yet; the sample-access handler will retry.

  const auto liveKey = pitchnetRegionKey(*region);
  ARA_DIAG("canvasRequest key=" + liveKey + " hasProject=" +
           juce::String(processor->hasAraRegionProject(liveKey) ? 1 : 0) +
           " needsHydration=" +
           juce::String(processor->araRegionProjectNeedsSourceHydration(liveKey)
                            ? 1 : 0));
  if (processor->hasAraRegionProject(liveKey) &&
      !processor->araRegionProjectNeedsSourceHydration(liveKey)) {
    processor->showAraRegionProjectIfActive(liveKey);
    return true;
  }
  if (!processor->hasAraRegionProject(liveKey)) {
    auto *pitchModification =
        region->getAudioModification<PitchNetAudioModification>();
    if (pitchModification != nullptr) {
      juce::MemoryBlock archive;
      if (pitchModification->copyProjectArchive(archive)) {
        processor->restoreAraRegionProject(liveKey, archive.getData(),
                                           archive.getSize());
        if (!processor->araRegionProjectNeedsSourceHydration(liveKey) &&
            processor->showAraRegionProjectIfActive(liveKey))
          return true;
      }
    }
  }

  // Analyse the whole audio modification rather than one region's slice. The
  // edits belong to the modification and every region referencing it is a
  // window onto the same material, so the project is stored in MODIFICATION
  // time with no leading timeline padding. Timeline placement is applied when
  // rendering and when drawing, not baked into the analysis.
  const double sourceSampleRate = source->getSampleRate();
  const auto sourceSampleCount = source->getSampleCount();
  if (sourceSampleCount <= 0 ||
      sourceSampleCount > std::numeric_limits<int>::max())
    return false;

  const int numSamples = static_cast<int>(sourceSampleCount);
  // The source's own channels (at most two): a polyphonic take keeps its
  // stereo image. The vocal path reads the first channel, as it always has.
  const int numChannels =
      juce::jlimit(1, 2, static_cast<int>(source->getChannelCount()));
  auto channels = std::make_shared<juce::AudioBuffer<float>>(numChannels, numSamples);
  channels->clear();

  juce::ARAAudioSourceReader reader(source);
  if (!reader.read(channels.get(), 0, numSamples, 0, true, numChannels > 1))
    return false;
  juce::AudioBuffer<float> buffer(1, numSamples);
  buffer.copyFrom(0, 0, *channels, 0, 0, numSamples);

  // ARA region archives retain edit data, but not project waveforms or mel.
  // Reattach the source and rebuild mel/rendered audio now, without running
  // pitch detection or note segmentation again.
  if (processor->hasAraRegionProject(liveKey) &&
      processor->hydrateAraRegionProject(liveKey, buffer,
                                         sourceSampleRate, channels)) {
    processor->showAraRegionProjectIfActive(liveKey);
    return true;
  }

  auto *pitchModification =
      region->getAudioModification<PitchNetAudioModification>();
  ARA_DIAG("canvasFallThroughToAnalyse key=" + liveKey + " hasProject=" +
           juce::String(processor->hasAraRegionProject(liveKey) ? 1 : 0) +
           " needsHydration=" +
           juce::String(processor->araRegionProjectNeedsSourceHydration(liveKey)
                            ? 1 : 0) +
           " sourceSamples=" + juce::String(numSamples));
  processor->analyzeAraRegionForCanvas(liveKey, pitchModification,
                                       /*startSampleInModification*/ 0,
                                       /*timelineOffsetSeconds*/ 0.0, buffer,
                                       sourceSampleRate, std::move(channels));
  return true;
}

void PitchNetDocumentController::setCurrentPlaybackRegion(
    juce::ARAPlaybackRegion *region) {
  if (region == nullptr || region->getAudioModification() == nullptr)
    return;

  currentPlaybackRegion = region;
  currentRegionSequence = region->getRegionSequence();
  currentAudioSource = region->getAudioModification()->getAudioSource();
  currentDocument = currentAudioSource ? currentAudioSource->getDocument()
                                       : currentDocument;
  if (!hostEditing)
    refreshHostMusicalTimeline();
}

void PitchNetDocumentController::willDestroyAudioSource(
    juce::ARAAudioSource *audioSource) {
  if (audioSource == currentAudioSource)
    currentAudioSource = nullptr;
}

void PitchNetDocumentController::didAddPlaybackRegionToRegionSequence(
    juce::ARARegionSequence *regionSequence,
    juce::ARAPlaybackRegion *playbackRegion) {
  if (!regionSequence || !playbackRegion)
    return;

  if (!currentPlaybackRegions.empty() ||
      (currentRegionSequence && currentRegionSequence != regionSequence))
    return;

  currentRegionSequence = regionSequence;
  currentPlaybackRegion = playbackRegion;
  currentDocument = regionSequence->getDocument();
}

void PitchNetDocumentController::willDestroyRegionSequence(
    juce::ARARegionSequence *regionSequence) {
  if (regionSequence != currentRegionSequence)
    return;

  currentRegionSequence = nullptr;
  currentPlaybackRegion = nullptr;
}

juce::ScopedTryReadLock PitchNetDocumentController::getProcessingLock() {
  return juce::ScopedTryReadLock{processBlockLock};
}

void PitchNetDocumentController::willBeginEditing(juce::ARADocument *document) {
  juce::ignoreUnused(document);
  hostEditing = true;
  deferredRegionUpdates.clear();

  // Exclude the audio thread for the duration of the host's graph edit. Paired
  // with exitWrite() in didEndEditing(); both must run exactly once per cycle.
  //
  // There is no longer anything to snapshot here. Edits belong to the audio
  // modification, so regions the host creates during this cycle - split parts,
  // glued events, duplicates - already resolve to the state they should have
  // through the modification they reference.
  ARA_DIAG("editBegin");
  processBlockLock.enterWrite();
}

void PitchNetDocumentController::didEndEditing(juce::ARADocument *document) {
  juce::ignoreUnused(document);
  hostEditing = false;

  // The graph is stable again. Let the audio thread back in before the tail
  // below, which reads source audio and dispatches analysis and must not run
  // with the render path locked out.
  processBlockLock.exitWrite();
  ARA_DIAG("editEnd");

  auto updates = std::move(deferredRegionUpdates);
  deferredRegionUpdates.clear();
  for (auto *region : updates)
    didUpdatePlaybackRegionProperties(region);

  // Tempo map edits, region moves and context changes all land here; the
  // refresh only notifies the editor when the result actually changed.
  refreshHostMusicalTimeline();
  drainPendingDescriptorRefreshes();
  flushPendingAraRegionProjects();

  if (currentPlaybackRegion != nullptr) {
    if (auto reg = findRegistrationForRegion(currentPlaybackRegion)) {
      std::lock_guard<std::recursive_mutex> lk(reg->lifecycleMutex);
      if (reg->alive.load(std::memory_order_acquire) &&
          reg->processor != nullptr &&
          reg->processor->getMainComponent() != nullptr) {
        reg->processor->setActiveAraRegion(currentPlaybackRegion);
        requestRegionCanvasAnalysis(currentPlaybackRegion, reg->processor);
      }
    }
  }
}

void PitchNetDocumentController::snapshotRegionState(
    juce::ARAPlaybackRegion &region) {
  auto *modification = region.getAudioModification<PitchNetAudioModification>();
  if (modification == nullptr)
    return;
  // Flush the editor's live Project into the modification, which owns it.
  // What used to follow - archive->archive and processed->processed copies -
  // was a re-filing from the live key to the archived key. With one keyless
  // slot per modification those would copy a slot onto itself.
  auto reg = findRegistrationForRegion(&region);
  if (!reg)
    return;

  juce::MemoryBlock archive;
  bool ok = false;
  {
    std::lock_guard<std::recursive_mutex> lk(reg->lifecycleMutex);
    if (reg->alive.load(std::memory_order_acquire) && reg->processor != nullptr)
      ok = reg->processor->serializeAraRegionProject(pitchnetRegionKey(region), archive);
  }
  if (ok)
    modification->setProjectArchive(archive.getData(), archive.getSize());
}

void PitchNetDocumentController::didUpdateAudioModificationProperties(
    juce::ARAAudioModification *audioModification) {
  if (auto *modification =
          dynamic_cast<PitchNetAudioModification *>(audioModification)) {
    // Nothing to re-key: state is keyless and owned by this object, and the
    // constructor already deep-copied it from any clone source. The persistent
    // ID is logged precisely because it is the string that moves underneath
    // us - REAPER rewrites it here on a project's first save.
    ARA_DIAG("modProps mod=" + ARA_DIAG_PTR(modification) +
             " liveKey=" + modification->getLiveKey() +
             " id=" + juce::String(modification->getPersistentID()) +
             " hasArchive=" +
             juce::String(modification->hasProjectArchive() ? 1 : 0));
  }
}

void PitchNetDocumentController::willDeactivateAudioModificationForUndoHistory(
    juce::ARAAudioModification *audioModification, bool deactivate) {
  // ARA requires the host to destroy every playback region before deactivating
  // a modification, and reading or updating a deactivated one is invalid. Drop
  // the canvas binding but keep the cached state: redo can reactivate this same
  // object, and the host is not required to re-restore it from an archive.
  if (!deactivate)
    return;

  if (auto *modification =
          dynamic_cast<PitchNetAudioModification *>(audioModification)) {
    auto regs = snapshotRegisteredProcessors();
    if (auto fallback = getRegionCanvasRegistration();
        fallback &&
        std::find(regs.begin(), regs.end(), fallback) == regs.end())
      regs.push_back(fallback);
    for (const auto &reg : regs) {
      if (!reg)
        continue;
      std::lock_guard<std::recursive_mutex> lk(reg->lifecycleMutex);
      if (reg->alive.load(std::memory_order_acquire) && reg->processor != nullptr)
        reg->processor->releaseAraModificationCanvas(modification);
    }
  }
}

void PitchNetDocumentController::willDestroyAudioModification(
    juce::ARAAudioModification *audioModification) {
  auto *modification =
      dynamic_cast<PitchNetAudioModification *>(audioModification);
  if (modification == nullptr)
    return;

  if (currentPlaybackRegion != nullptr &&
      currentPlaybackRegion->getAudioModification() == audioModification) {
    currentPlaybackRegion = nullptr;
  }
  for (auto *region : audioModification->getPlaybackRegions<juce::ARAPlaybackRegion>()) {
    auto *expected = region;
    previewState.previewedRegion.compare_exchange_strong(expected, nullptr);
  }
  currentPlaybackRegions.erase(
      std::remove_if(currentPlaybackRegions.begin(),
                     currentPlaybackRegions.end(),
                     [audioModification](auto *region) {
                       return region == nullptr ||
                              region->getAudioModification() ==
                                  audioModification;
                     }),
      currentPlaybackRegions.end());

  {
    auto regs = snapshotRegisteredProcessors();
    if (auto fallback = getRegionCanvasRegistration();
        fallback &&
        std::find(regs.begin(), regs.end(), fallback) == regs.end())
      regs.push_back(fallback);
    for (const auto &reg : regs) {
      if (!reg)
        continue;
      std::lock_guard<std::recursive_mutex> lk(reg->lifecycleMutex);
      if (reg->alive.load(std::memory_order_acquire) && reg->processor != nullptr)
        reg->processor->forgetAraModification(modification);
    }
  }
}

void PitchNetDocumentController::didAddPlaybackRegionToAudioModification(
    juce::ARAAudioModification *audioModification,
    juce::ARAPlaybackRegion *playbackRegion) {
  if (!audioModification)
    return;

  if (playbackRegion != nullptr)
    ARA_DIAG("regionAdd region=" + ARA_DIAG_PTR(playbackRegion) +
             " mod=" + ARA_DIAG_PTR(audioModification) +
             " id=" + juce::String(audioModification->getPersistentID()) +
             " startInMod=" +
             juce::String(playbackRegion->getStartInAudioModificationSamples()) +
             " playback=[" +
             juce::String(playbackRegion->getStartInPlaybackTime(), 3) + "," +
             juce::String(playbackRegion->getEndInPlaybackTime(), 3) + "]");

  auto *audioSource = audioModification->getAudioSource();
  auto *document = audioSource ? audioSource->getDocument() : currentDocument;
  clearStaleRegionSequenceFilter(document);

  // Do not use shouldProcessPlaybackRegion() here.  Once the controller has
  // any tracked regions that predicate is a membership test, and a genuinely
  // new region cannot be a member until this callback inserts it below.  That
  // circular check made every live add get ignored until reopening the editor
  // rebuilt currentPlaybackRegions from the host.
  if (playbackRegion != nullptr && currentRegionSequence != nullptr &&
      playbackRegion->getRegionSequence() != currentRegionSequence)
    return;

  currentAudioSource = audioSource;
  currentDocument = document;
  currentPlaybackRegion = playbackRegion;
  if (playbackRegion &&
      std::find(currentPlaybackRegions.begin(), currentPlaybackRegions.end(),
                playbackRegion) == currentPlaybackRegions.end())
    currentPlaybackRegions.push_back(playbackRegion);
  currentRegionSequence = playbackRegion ? playbackRegion->getRegionSequence()
                                         : currentRegionSequence;

  // A region added while the editor is open is also the region the user is
  // creating, so make it the active canvas region immediately.  Do this only
  // with a live editor: the headless add/restore path already establishes its
  // selection when the editor is constructed, and pre-selecting it here would
  // make that later selection look like a no-op.
  if (!hostEditing && playbackRegion != nullptr) {
    if (auto reg = findRegistrationForRegion(playbackRegion)) {
      std::lock_guard<std::recursive_mutex> lk(reg->lifecycleMutex);
      if (reg->alive.load(std::memory_order_acquire) &&
          reg->processor != nullptr &&
          reg->processor->getMainComponent() != nullptr)
        reg->processor->setActiveAraRegion(playbackRegion);
    }
  }
}

void PitchNetDocumentController::willRemovePlaybackRegionFromAudioModification(
    juce::ARAAudioModification *audioModification,
    juce::ARAPlaybackRegion *playbackRegion) {
  if (!audioModification || !playbackRegion)
    return;

  snapshotRegionState(*playbackRegion);

  if (!shouldProcessPlaybackRegion(playbackRegion))
    return;

  auto *audioSource = audioModification->getAudioSource();
  if (!audioSource)
    return;

  deferredRegionUpdates.erase(std::remove(deferredRegionUpdates.begin(),
      deferredRegionUpdates.end(), playbackRegion), deferredRegionUpdates.end());
  {
    auto *expected = playbackRegion;
    previewState.previewedRegion.compare_exchange_strong(expected, nullptr);
  }
  if (playbackRegion == currentPlaybackRegion)
    currentPlaybackRegion = nullptr;
  currentPlaybackRegions.erase(std::remove(currentPlaybackRegions.begin(),
                                           currentPlaybackRegions.end(),
                                           playbackRegion),
                               currentPlaybackRegions.end());

  // snapshotRegionState() preserves an archive for version reactivation.
  // Release the live Project and undo manager in willDestroyPlaybackRegion().
  currentDocument = audioSource->getDocument();
}

void PitchNetDocumentController::didUpdatePlaybackRegionProperties(
    juce::ARAPlaybackRegion *playbackRegion) {
  if (playbackRegion != nullptr)
    ARA_DIAG("regionProps region=" + ARA_DIAG_PTR(playbackRegion) +
             " mod=" + ARA_DIAG_PTR(playbackRegion->getAudioModification()) +
             " startInMod=" +
             juce::String(playbackRegion->getStartInAudioModificationSamples()) +
             " playback=[" +
             juce::String(playbackRegion->getStartInPlaybackTime(), 3) + "," +
             juce::String(playbackRegion->getEndInPlaybackTime(), 3) + "]" +
             " hostEditing=" + juce::String(hostEditing ? 1 : 0));
  if (!playbackRegion)
    return;

  if (hostEditing) {
    deferredRegionUpdates.push_back(playbackRegion);
    return;
  }

  const auto updatedKey = pitchnetRegionKey(*playbackRegion);
  if (!shouldProcessPlaybackRegion(playbackRegion))
    return;

  // ARA hosts may update several regions in one edit transaction. While a new
  // region is being analysed, a property update from an older region must not
  // steal its canvas. Once analysis is idle, however, some hosts report a
  // manual region drag only as a property update (without a preceding editor
  // selection notification). In that case the moved region must become active
  // here, otherwise its boundary moves while its cached notes/waveform remain
  // at the old position until the editor is reopened.
  auto ownerReg = findRegistrationForRegion(playbackRegion);
  std::unique_lock<std::recursive_mutex> ownerLock;
  PitchNetAudioProcessor *processor = nullptr;
  if (ownerReg) {
    ownerLock = std::unique_lock<std::recursive_mutex>(ownerReg->lifecycleMutex);
    if (ownerReg->alive.load(std::memory_order_acquire))
      processor = ownerReg->processor;
  }
  const bool isProcessorActiveRegion =
      processor != nullptr && updatedKey == processor->getActiveAraRegionKey();
  const bool hasNoProcessorSelection =
      processor == nullptr || processor->getActiveAraRegionKey().isEmpty();
  const bool canFollowMovedRegion =
      processor != nullptr && !isProcessorActiveRegion &&
      !processor->isAraRegionCanvasAnalysisPending();

  if (isProcessorActiveRegion || hasNoProcessorSelection ||
      canFollowMovedRegion) {
    if (auto *audioModification = playbackRegion->getAudioModification()) {
      currentAudioSource = audioModification->getAudioSource();
      currentDocument = currentAudioSource ? currentAudioSource->getDocument()
                                           : currentDocument;
      currentPlaybackRegion = playbackRegion;
      currentRegionSequence = playbackRegion->getRegionSequence();
    }
  }

  if (canFollowMovedRegion)
    processor->setActiveAraRegion(playbackRegion);
  else if (processor != nullptr)
    processor->updateActiveAraRegionProperties(playbackRegion);
}

void PitchNetDocumentController::willDestroyPlaybackRegion(
    juce::ARAPlaybackRegion *playbackRegion) {
  deferredRegionUpdates.erase(std::remove(deferredRegionUpdates.begin(),
      deferredRegionUpdates.end(), playbackRegion), deferredRegionUpdates.end());
  {
    auto *expected = playbackRegion;
    previewState.previewedRegion.compare_exchange_strong(expected, nullptr);
  }
  if (playbackRegion == currentPlaybackRegion)
    currentPlaybackRegion = nullptr;
  {
    auto regs = snapshotRegisteredProcessors();
    if (auto fallback = getRegionCanvasRegistration();
        fallback &&
        std::find(regs.begin(), regs.end(), fallback) == regs.end())
      regs.push_back(fallback);
    for (const auto &reg : regs) {
      if (!reg)
        continue;
      std::lock_guard<std::recursive_mutex> lk(reg->lifecycleMutex);
      if (reg->alive.load(std::memory_order_acquire) && reg->processor != nullptr)
        reg->processor->forgetAraPlaybackRegion(playbackRegion);
    }
  }

  // Edit state belongs to the audio modification, and this key is shared by
  // every region referencing it, so dropping it here destroyed the Project and
  // undo history of every sibling - splitting a clip and then deleting one
  // slice lost the edits on the others. It is also wrong for a modification
  // that legitimately outlives its regions, such as an inactive track version.
  // Only willDestroyAudioModification() may erase modification-owned state.
}

// ---------------------------------------------------------------------------
// Host tempo map (#30)
// ---------------------------------------------------------------------------

void PitchNetDocumentController::doUpdateMusicalContextContent(
    juce::ARAMusicalContext *musicalContext,
    juce::ARAContentUpdateScopes scopeFlags) {
  juce::ignoreUnused(musicalContext);
  // Tempo and bar signatures are timeline content, the chord track harmonic.
  if (!scopeFlags.affectTimeline() && !scopeFlags.affectHarmonies())
    return;

  // Content updates arrive inside the host's editing cycle; read the map once
  // the graph is consistent again.
  if (hostEditing) {
    hostMusicalTimelineDirty = true;
    return;
  }
  refreshHostMusicalTimeline();
}

void PitchNetDocumentController::willDestroyMusicalContext(
    juce::ARAMusicalContext *musicalContext) {
  juce::ignoreUnused(musicalContext);
  // The context may still be the current one; re-resolve after the host has
  // finished removing it.
  hostMusicalTimelineDirty = true;
}

juce::ARAMusicalContext *
PitchNetDocumentController::findCurrentMusicalContext() const {
  if (currentPlaybackRegion != nullptr)
    if (auto *sequence = currentPlaybackRegion->getRegionSequence())
      if (auto *context = sequence->getMusicalContext())
        return context;

  if (currentRegionSequence != nullptr)
    if (auto *context = currentRegionSequence->getMusicalContext())
      return context;

  if (currentDocument != nullptr) {
    const auto &contexts = currentDocument->getMusicalContexts();
    if (!contexts.empty())
      return contexts.front();
  }

  return nullptr;
}

void PitchNetDocumentController::refreshHostMusicalTimeline() {
  hostMusicalTimelineDirty = false;

  std::optional<pitchnet::ara::MusicalTimeline> timeline;
  std::vector<polyphonic::ChordSpan> chords;
  if (auto *context = findCurrentMusicalContext()) {
    const ARA::PlugIn::HostContentReader<ARA::kARAContentTypeTempoEntries>
        tempoReader(context);
    if (tempoReader && tempoReader.getEventCount() >= 2) {
      std::vector<pitchnet::ara::TempoMapEntry> tempoEntries;
      tempoEntries.reserve(static_cast<size_t>(tempoReader.getEventCount()));
      for (ARA::ARAInt32 i = 0; i < tempoReader.getEventCount(); ++i)
        if (const auto *entry = tempoReader.getDataPtrForEvent(i))
          tempoEntries.push_back({entry->timePosition, entry->quarterPosition});

      std::vector<pitchnet::ara::BarSignatureEntry> barSignatures;
      const ARA::PlugIn::HostContentReader<ARA::kARAContentTypeBarSignatures>
          barReader(context);
      if (barReader) {
        barSignatures.reserve(static_cast<size_t>(barReader.getEventCount()));
        for (ARA::ARAInt32 i = 0; i < barReader.getEventCount(); ++i)
          if (const auto *entry = barReader.getDataPtrForEvent(i))
            barSignatures.push_back(
                {static_cast<int>(entry->numerator),
                 static_cast<int>(entry->denominator), entry->position});
      }

      // PitchNet's grid holds a single tempo, so use the one in effect where
      // the edited region starts.
      const double regionStart =
          currentPlaybackRegion != nullptr
              ? currentPlaybackRegion->getStartInPlaybackTime()
              : 0.0;
      timeline = pitchnet::ara::musicalTimelineAt(tempoEntries, barSignatures,
                                                  regionStart);

      // The host's chord track (Studio One, for example), placed on its
      // tempo map. A host that has none gives no reader or no events; the
      // plug-in then shows no chord track.
      const ARA::PlugIn::HostContentReader<ARA::kARAContentTypeSheetChords>
          chordReader(context);
      if (chordReader && chordReader.getEventCount() > 0) {
        std::vector<pitchnet::ara::SheetChordEntry> sheet;
        sheet.reserve(static_cast<size_t>(chordReader.getEventCount()));
        for (ARA::ARAInt32 i = 0; i < chordReader.getEventCount(); ++i)
          if (const auto *entry = chordReader.getDataPtrForEvent(i)) {
            pitchnet::ara::SheetChordEntry chord;
            chord.quarterPosition = entry->position;
            chord.root = static_cast<int>(entry->root);
            chord.bass = static_cast<int>(entry->bass);
            for (size_t k = 0; k < chord.intervals.size(); ++k)
              chord.intervals[k] = static_cast<std::uint8_t>(entry->intervals[k]);
            if (entry->name != nullptr)
              chord.name = entry->name;
            sheet.push_back(std::move(chord));
          }
        chords = pitchnet::ara::sheetChordSpans(tempoEntries, sheet);
      }
    }
  }

  const bool chordsChanged = chords != hostChords;
  hostChords = std::move(chords);

  const bool changed =
      timeline.has_value() != hostMusicalTimeline.has_value() ||
      (timeline && (std::abs(timeline->bpm - hostMusicalTimeline->bpm) > 1.0e-6 ||
                    timeline->numerator != hostMusicalTimeline->numerator ||
                    timeline->denominator != hostMusicalTimeline->denominator ||
                    timeline->hasBarSignature !=
                        hostMusicalTimeline->hasBarSignature));
  hostMusicalTimeline = timeline;

  ARA_DIAG("tempoMap " +
           (timeline ? juce::String(timeline->bpm, 3) + " bpm " +
                           juce::String(timeline->numerator) + "/" +
                           juce::String(timeline->denominator)
                     : juce::String("unavailable")));

  ARA_DIAG("sheetChords " + juce::String(static_cast<int>(hostChords.size())));

  if (changed)
    pushHostMusicalTimelineToEditor();
  if (chordsChanged)
    pushHostChordsToEditor();
}

void PitchNetDocumentController::pushHostChordsToEditor() {
  if (mainComponent != nullptr)
    mainComponent->updateHostChords(hostChords);
}

void PitchNetDocumentController::pushHostMusicalTimelineToEditor() {
  if (mainComponent == nullptr)
    return;

  if (hostMusicalTimeline)
    mainComponent->updateHostMusicalTimeline(
        true, hostMusicalTimeline->bpm, hostMusicalTimeline->numerator,
        hostMusicalTimeline->denominator, hostMusicalTimeline->hasBarSignature);
  else
    mainComponent->updateHostMusicalTimeline(false, 0.0, 0, 0, false);
}
// Takes MODIFICATION seconds, because that is the space the Project - and so
// the piano roll the user is selecting in - lives in. Previously it took
// playback seconds while its only caller passed modification seconds, so the
// two agreed only while a region sat at timeline zero. Move the event and
// auditioning a span before the region start found no region at all (silence),
// while a span after it played audio offset by the region's timeline position.
void PitchNetDocumentController::startPreviewRange(
    double previewStartInModificationSeconds,
    double previewEndInModificationSeconds) {
  if (!currentDocument)
    return;

  // No time-stretching is supported, so a region's modification span and its
  // playback span have the same length.
  const auto regionSpanInModification = [](const juce::ARAPlaybackRegion *r) {
    const double start = r->getStartInAudioModificationTime();
    return std::pair<double, double>{
        start, start + (r->getEndInPlaybackTime() - r->getStartInPlaybackTime())};
  };

  const auto coversRequestedSpan = [&](const juce::ARAPlaybackRegion *r) {
    if (r == nullptr)
      return false;
    if (currentRegionSequence && r->getRegionSequence() != currentRegionSequence)
      return false;
    const auto [startInMod, endInMod] = regionSpanInModification(r);
    return previewEndInModificationSeconds > startInMod &&
           previewStartInModificationSeconds < endInMod;
  };

  // Prefer the region the user actually selected in the host. Splitting an
  // event produces several playback regions aliasing ONE audio modification,
  // so they all share a persistent ID and cannot be told apart by key - but the
  // host reports the selection through ARAViewSelection, and the editor stores
  // the resolved region here. Without this the search below simply takes the
  // first region that happens to overlap, which for duplicates means auditioning
  // through whichever copy the document enumerates first rather than the one
  // being edited.
  juce::ARAPlaybackRegion *previewRegion = nullptr;
  if (auto *selected = getCurrentPlaybackRegion(); coversRequestedSpan(selected))
    previewRegion = selected;

  // Nothing selected, or the selection does not cover the requested span: fall
  // back to whichever region overlaps it.
  if (previewRegion == nullptr) {
    for (auto *source : currentDocument->getAudioSources<juce::ARAAudioSource>()) {
      if (!source)
        continue;
      for (auto *modification : source->getAudioModifications()) {
        if (!modification)
          continue;
        for (auto *region : modification->getPlaybackRegions()) {
          if (!region ||
              (currentRegionSequence &&
               region->getRegionSequence() != currentRegionSequence))
            continue;
          const auto [regionStartInMod, regionEndInMod] =
              regionSpanInModification(region);
          if (previewEndInModificationSeconds > regionStartInMod &&
              previewStartInModificationSeconds < regionEndInMod) {
            previewRegion = region;
            break;
          }
        }
        if (previewRegion)
          break;
      }
      if (previewRegion)
        break;
    }
  }

  if (!previewRegion)
    return;

  // Clamp in modification space, then convert to the playback time the render
  // path downstream expects.
  const auto [regionStartInMod, regionEndInMod] =
      regionSpanInModification(previewRegion);
  const double startInMod = juce::jlimit(regionStartInMod, regionEndInMod,
                                         previewStartInModificationSeconds);
  const double endInMod = juce::jlimit(regionStartInMod, regionEndInMod,
                                       previewEndInModificationSeconds);
  if (endInMod <= startInMod)
    return;

  const double modificationToPlayback =
      previewRegion->getStartInPlaybackTime() - regionStartInMod;
  previewState.previewStartTime.store(startInMod + modificationToPlayback);
  previewState.previewEndTime.store(endInMod + modificationToPlayback);
  previewState.previewClaimedRenderer.store(nullptr);
  previewState.previewedRegion.store(previewRegion);
  // Last, so a render thread that observes the bump also sees the new range.
  previewState.previewGeneration.fetch_add(1, std::memory_order_release);

  // Model thread. A host may preview a region it never assigned to an editor
  // renderer, in which case no assignment callback fires and the renderer has
  // no reader for it. Ask for one now; the renderer does the thread bridging.
  for (auto *renderer :
       getDocumentController()->getEditorRenderers<PitchNetEditorRenderer>())
    if (renderer != nullptr)
      renderer->requestReaderConfiguration();
}

void PitchNetDocumentController::startPreviewAudio(
    const juce::AudioBuffer<float> &buffer, double sampleRate, bool loop) {
  if (buffer.getNumSamples() <= 0)
    return;
  const double sourceRate = sampleRate > 0.0 ? sampleRate : 44100.0;
  const double rendererRate = previewState.editorRendererSampleRate.load();
  auto preview = std::make_shared<juce::AudioBuffer<float>>(
      resampleAuditionBuffer(buffer, sourceRate,
                             rendererRate > 0.0 ? rendererRate : sourceRate));
  if (preview->getNumSamples() <= 0 || preview->getNumChannels() <= 0)
    return;
  previewState.auditionLoop.store(loop);
  std::atomic_store(&previewState.auditionBuffer, std::move(preview));
  // startPreviewRange() has already selected a region and caused the host's
  // normal preview signal flow to run. Keep that selection intact while the
  // editor renderer substitutes this temporary resampled audition buffer.
  // Do not release the selected renderer for each drag update: another ARA
  // renderer may claim it and leave this editor's output silent.
  if (!previewState.auditionActive.exchange(true))
    previewState.previewClaimedRenderer.store(nullptr);
}

void PitchNetDocumentController::stopPreview() {
  previewState.auditionActive.store(false);
  std::atomic_store(&previewState.auditionBuffer,
                    std::shared_ptr<juce::AudioBuffer<float>>{});
  previewState.previewStartTime.store(0.0);
  previewState.previewEndTime.store(0.0);
  previewState.previewedRegion.store(nullptr);
  previewState.previewClaimedRenderer.store(nullptr);
}

juce::ARAPlaybackRenderer *
PitchNetDocumentController::doCreatePlaybackRenderer() noexcept {
  ensureHeadlessPlaybackBinding();
  return new PitchNetPlaybackRenderer(
      ARADocumentControllerSpecialisation::getDocumentController());
}

juce::ARAEditorRenderer *PitchNetDocumentController::doCreateEditorRenderer() {
  return new PitchNetEditorRenderer(
      ARADocumentControllerSpecialisation::getDocumentController());
}

juce::ARAPlaybackRegion *PitchNetDocumentController::doCreatePlaybackRegion(
    juce::ARAAudioModification *modification,
    ARA::ARAPlaybackRegionHostRef hostRef) {
  return new PitchNetPlaybackRegion(modification, hostRef);
}

juce::ARAAudioModification *PitchNetDocumentController::doCreateAudioModification(
    juce::ARAAudioSource *audioSource,
    ARA::ARAAudioModificationHostRef hostRef,
    const juce::ARAAudioModification *optionalModificationToClone) {
  if (optionalModificationToClone != nullptr)
    for (auto *region : optionalModificationToClone
                            ->getPlaybackRegions<juce::ARAPlaybackRegion>())
      if (region != nullptr)
        snapshotRegionState(*region);

  auto *created = new PitchNetAudioModification(audioSource, hostRef,
                                               optionalModificationToClone);
  ARA_DIAG("createMod mod=" + ARA_DIAG_PTR(created) +
           " src=" + ARA_DIAG_PTR(audioSource) + " clonedFrom=" +
           (optionalModificationToClone
                ? ARA_DIAG_PTR(optionalModificationToClone) + " cloneSrcId=" +
                      juce::String(
                          optionalModificationToClone->getPersistentID())
                : juce::String("none")) +
           " idAtCreate=" + juce::String(created->getPersistentID()));
  return created;
}

bool PitchNetDocumentController::doRestoreObjectsFromStream(
    juce::ARAInputStream &input,
    const juce::ARARestoreObjectsFilter *filter) noexcept {
  auto dataSize = input.readInt64();
  if (dataSize == kPitchNetAraModificationArchiveMagic) {
    const auto version = input.readInt();
    if (version < 3 || version > kPitchNetAraModificationArchiveVersion)
      return !input.failed();

    // See the version constant: pre-v4 payloads are timeline-anchored and
    // cannot be mapped into the modification-time model, so they are consumed
    // and dropped rather than restored.
    const bool payloadIsUsable =
        version >= kPitchNetAraFirstModificationTimeArchiveVersion;

    auto restoreProjectArchive = [this](const juce::MemoryBlock &data) {
      if (data.getSize() == 0)
        return;

      restoreProjectStateToDocument(data.getData(), data.getSize());

      std::shared_ptr<AraProcessorRegistration> ownerReg;
      {
        const juce::ScopedLock lock(registeredProcessorsLock);
        ownerReg = owningRegistration;
      }
      bool ownerIsStub = false;
      if (ownerReg) {
        std::lock_guard<std::recursive_mutex> lk(ownerReg->lifecycleMutex);
        if (ownerReg->alive.load(std::memory_order_acquire) &&
            ownerReg->processor != nullptr)
          ownerIsStub = isPlaybackOnlyStubRank(
              processorOwnershipRank(ownerReg->processor));
      }

      std::function<bool(const void *, size_t)> restoreCopy;
      {
        const juce::ScopedLock lock(persistenceLock);
        if (!ownerIsStub)
          restoreCopy = restoreProjectStateCallback;
        if (!restoreCopy && (ownerIsStub || !mainComponent)) {
          pendingRestoredProjectData = data;
          ++pendingRestoredProjectSerial;
        }
      }

      if (restoreCopy) {
        restoreCopy(data.getData(), data.getSize());
      } else if (!ownerIsStub && mainComponent) {
        juce::String jsonString(
            juce::CharPointer_UTF8(static_cast<const char *>(data.getData())),
            data.getSize());
        mainComponent->restoreProjectJson(jsonString);
      }
    };

    const auto documentArchiveSize = input.readInt64();
    if (documentArchiveSize < 0 ||
        documentArchiveSize > std::numeric_limits<int>::max())
      return false;

    juce::MemoryBlock documentData(static_cast<size_t>(documentArchiveSize));
    if (documentArchiveSize > 0 &&
        input.read(documentData.getData(),
                   static_cast<int>(documentArchiveSize)) !=
            documentArchiveSize)
      return false;

    if (payloadIsUsable)
      restoreProjectArchive(documentData);

    const auto numAudioModifications = input.readInt64();
    for (juce::int64 i = 0; i < numAudioModifications; ++i) {
      const auto persistentID = input.readString();

      // Match the modification first so per-region audio (which has no size
      // prefix) can be read or skipped inline, keeping the stream aligned.
      auto *audioModification =
          filter ? filter->getAudioModificationToRestoreStateWithID<
                       juce::ARAAudioModification>(
                       persistentID.getCharPointer())
                 : nullptr;
      auto *pitchModification =
          dynamic_cast<PitchNetAudioModification *>(audioModification);

      ARA_DIAG("restoreMod archivedId=" + persistentID +
               " matched=" + juce::String(audioModification != nullptr ? 1 : 0) +
               " version=" + juce::String(version) +
               " payloadUsable=" + juce::String(payloadIsUsable ? 1 : 0));

      // Per region: a project JSON and, optionally, rendered processed audio.
      // Read in stream order; restore when the region is matched, otherwise
      // consume the bytes so the stream stays aligned.
      const int numRegions = input.readInt();
      for (int r = 0; r < numRegions; ++r) {
        const int regionIndex = input.readInt();
        const auto jsonSize = input.readInt64();
        if (jsonSize < 0 || jsonSize > std::numeric_limits<int>::max())
          return false;
        juce::MemoryBlock json(static_cast<size_t>(jsonSize));
        if (jsonSize > 0 &&
            input.read(json.getData(), static_cast<int>(jsonSize)) != jsonSize)
          return false;
        const int hasAudio = input.readInt();

        // Legacy archives carry one entry per region index; live identity is
        // the modification, so every entry restores into the same slot.
        juce::ignoreUnused(regionIndex);
        // The archived persistent ID has now done its only job - asking the
        // host's filter which live modification this payload belongs to. From
        // here on identity is the live object, so restored state is filed
        // under its live key. Filing under the archived string is what broke:
        // REAPER reports one form at restore and another moments later.
        const auto liveKey = audioModification != nullptr
                                 ? pitchnetModificationKey(*audioModification)
                                 : juce::String();

        ARA_DIAG("restoreEntry archivedId=" + persistentID +
                 " regionIndex=" + juce::String(regionIndex) + " liveKey=" +
                 (liveKey.isEmpty() ? juce::String("none") : liveKey) +
                 " jsonBytes=" + juce::String((int)json.getSize()) +
                 " hasAudio=" + juce::String(hasAudio));
        if (payloadIsUsable && liveKey.isNotEmpty())
          restoreAraRegionProjectOrPend(liveKey, json.getData(),
                                        json.getSize());
        if (payloadIsUsable && pitchModification != nullptr &&
            json.getSize() > 0)
          pitchModification->setProjectArchive(json.getData(), json.getSize());

        if (hasAudio != 0) {
          if (payloadIsUsable && pitchModification != nullptr) {
            if (!pitchModification->readProcessedAudioFromStream(input))
              return false;
          } else if (!PitchNetAudioModification::skipProcessedAudioFromStream(
                         input)) {
            return false;
          }
        }
      }

      if (!audioModification)
        continue;

      audioModification->notifyContentChanged(
          juce::ARAContentUpdateScopes::samplesAreAffected(), false);
      for (auto *region : audioModification->getPlaybackRegions())
        if (region)
          region->notifyContentChanged(
              juce::ARAContentUpdateScopes::samplesAreAffected(), false);
    }

    return !input.failed();
  }

  if (dataSize <= 0)
    return true;

  juce::MemoryBlock data;
  data.setSize(static_cast<size_t>(dataSize));
  input.read(data.getData(), static_cast<int>(dataSize));

  restoreProjectStateToDocument(data.getData(), data.getSize());

  {
    std::shared_ptr<AraProcessorRegistration> ownerReg;
    {
      const juce::ScopedLock lock(registeredProcessorsLock);
      ownerReg = owningRegistration;
    }
    bool ownerIsStub = false;
    if (ownerReg) {
      std::lock_guard<std::recursive_mutex> lk(ownerReg->lifecycleMutex);
      if (ownerReg->alive.load(std::memory_order_acquire) &&
          ownerReg->processor != nullptr)
        ownerIsStub = isPlaybackOnlyStubRank(
            processorOwnershipRank(ownerReg->processor));
    }

    std::function<bool(const void *, size_t)> restoreCopy;
    {
      const juce::ScopedLock lock(persistenceLock);
      if (!ownerIsStub)
        restoreCopy = restoreProjectStateCallback;
      if (!restoreCopy && (ownerIsStub || !mainComponent)) {
        pendingRestoredProjectData = data;
        ++pendingRestoredProjectSerial;
      }
    }

    if (restoreCopy) {
      restoreCopy(data.getData(), data.getSize());
    } else if (!ownerIsStub && mainComponent) {
      juce::String jsonString(
          juce::CharPointer_UTF8(static_cast<const char *>(data.getData())),
          data.getSize());
      mainComponent->restoreProjectJson(jsonString);
    }
  }

  return !input.failed();
}

bool PitchNetDocumentController::doStoreObjectsToStream(
    juce::ARAOutputStream &output,
    const juce::ARAStoreObjectsFilter *filter) noexcept {
  std::shared_ptr<AraProcessorRegistration> ownerReg;
  {
    const juce::ScopedLock lock(registeredProcessorsLock);
    ownerReg = owningRegistration;
  }
  bool ownerIsStub = false;
  if (ownerReg) {
    std::lock_guard<std::recursive_mutex> lk(ownerReg->lifecycleMutex);
    if (ownerReg->alive.load(std::memory_order_acquire) &&
        ownerReg->processor != nullptr)
      ownerIsStub = isPlaybackOnlyStubRank(
          processorOwnershipRank(ownerReg->processor));
  }

  juce::MemoryBlock archiveData;
  std::function<bool(juce::MemoryBlock &)> serializeCopy;
  {
    const juce::ScopedLock lock(persistenceLock);
    if (!ownerIsStub)
      serializeCopy = serializeProjectStateCallback;
  }
  if (serializeCopy)
    serializeCopy(archiveData);
  else
    serializeDocumentProjectState(archiveData);

  if (archiveData.getSize() == 0)
    serializeDocumentProjectState(archiveData);

  if (archiveData.getSize() == 0 && mainComponent) {
    auto jsonString = mainComponent->serializeProjectJson();
    archiveData.append(jsonString.toRawUTF8(),
                       jsonString.getNumBytesAsUTF8());
  }

  if (filter) {
    const auto &audioModificationsToPersist =
        filter->getAudioModificationsToStore<juce::ARAAudioModification>();

    if (!audioModificationsToPersist.empty()) {
      if (!output.writeInt64(kPitchNetAraModificationArchiveMagic))
        return false;
      if (!output.writeInt(kPitchNetAraModificationArchiveVersion))
        return false;
      if (!output.writeInt64(static_cast<juce::int64>(archiveData.getSize())))
        return false;
      if (archiveData.getSize() > 0 &&
          !output.write(archiveData.getData(), archiveData.getSize()))
        return false;
      if (!output.writeInt64(
              static_cast<juce::int64>(audioModificationsToPersist.size())))
        return false;

      for (auto *audioModification : audioModificationsToPersist) {
        if (!audioModification)
          continue;

        // Two values, deliberately kept visibly separate. The archived ID is
        // the reconnection token and is written here and used nowhere else;
        // the live key below resolves state in memory and is never written.
        // Conflating them is the defect this change removes, and getting it
        // the wrong way round is silent - saving would write empty archives
        // while every diagnostic still reported success.
        const auto archivedModificationID =
            juce::String(audioModification->getPersistentID());
        const auto liveKey = pitchnetModificationKey(*audioModification);

        if (!output.writeString(archivedModificationID))
          return false;

        // One entry per audio modification. Identity is the modification, not
        // the playback region: every region referencing it is a window onto the
        // same edit layer, so a clip split into ten slices writes one payload
        // instead of ten copies of it. Archives written before this carry one
        // entry per region index; restore still reads them and collapses every
        // entry into this same slot.
        const auto *pitchModification =
            dynamic_cast<const PitchNetAudioModification *>(audioModification);
        struct RegionEntry {
          int index;
          juce::MemoryBlock json;
        };
        std::vector<RegionEntry> regionEntries;

        auto reg = findRegistrationForModificationKey(liveKey);
        if (!reg)
          reg = getRegionCanvasRegistration();
        juce::MemoryBlock json;

        // The processor owns the live Project, so prefer serialising it at the
        // instant the host asks us to save; the modification's cache can lag an
        // edit or an asynchronous resynthesis callback. Neither lookup needs a
        // live playback region, so an inactive track version whose regions the
        // host has removed still persists its edits here rather than needing a
        // separate branch.
        bool hasProject = false;
        if (reg && liveKey.isNotEmpty()) {
          std::lock_guard<std::recursive_mutex> lk(reg->lifecycleMutex);
          if (reg->alive.load(std::memory_order_acquire) &&
              reg->processor != nullptr)
            hasProject = reg->processor->serializeAraRegionProject(liveKey, json);
        }
        if (!hasProject && pitchModification != nullptr)
          hasProject = pitchModification->copyProjectArchive(json);

        ARA_DIAG("store mod=" + ARA_DIAG_PTR(pitchModification) +
                 " liveKey=" + liveKey +
                 " archivedId=" + archivedModificationID + " regions=" +
                 juce::String((int)audioModification
                                  ->getPlaybackRegions<juce::ARAPlaybackRegion>()
                                  .size()) +
                 " hasProject=" + juce::String(hasProject ? 1 : 0) +
                 " bytes=" + juce::String((int)json.getSize()));

        if (hasProject && json.getSize() > 0) {
          if (pitchModification != nullptr)
            pitchModification->setProjectArchive(json.getData(),
                                                 json.getSize());
          regionEntries.push_back({0, std::move(json)});
        }

        if (!output.writeInt(static_cast<int>(regionEntries.size())))
          return false;
        for (const auto &entry : regionEntries) {
          if (!output.writeInt(entry.index))
            return false;
          if (!output.writeInt64(static_cast<juce::int64>(entry.json.getSize())))
            return false;
          if (entry.json.getSize() > 0 &&
              !output.write(entry.json.getData(), entry.json.getSize()))
            return false;

          // No key to disagree about: the predicate and the writer read the
          // one slot this modification owns, so a "yes" here is always
          // writable. If they could disagree, the failed write would abort the
          // whole archive.
          const bool hasAudio = pitchModification != nullptr &&
                                pitchModification->hasProcessedAudio();
          if (!output.writeInt(hasAudio ? 1 : 0))
            return false;
          if (hasAudio && !pitchModification->writeProcessedAudioToStream(output))
            return false;
        }
      }
      return true;
    }
  }

  output.writeInt64(static_cast<juce::int64>(archiveData.getSize()));
  return output.write(archiveData.getData(), archiveData.getSize());
}

#endif // JucePlugin_Enable_ARA
