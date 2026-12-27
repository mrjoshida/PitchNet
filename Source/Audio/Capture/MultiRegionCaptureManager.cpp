#include "MultiRegionCaptureManager.h"

#include "../../Models/Project.h"
#include "../../Utils/AudioResampler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>

namespace pitchnet::capture
{
namespace
{

constexpr std::int64_t kMaxBufferSamples = static_cast<std::int64_t>(std::numeric_limits<int>::max() / 2);
constexpr int kMaxChannels = 32;
constexpr double kMinSampleRate = 8000.0;
constexpr double kMaxSampleRate = 384000.0;

std::int64_t maxTimelineSamplesForRate(double sampleRate) noexcept
{
    if (!std::isfinite(sampleRate) || sampleRate <= 0.0)
        return 0;
    return static_cast<std::int64_t>(std::llround(sampleRate * 3600.0 * 24.0));
}

bool isValidSampleRate(double sr) noexcept
{
    return std::isfinite(sr) && sr >= kMinSampleRate && sr <= kMaxSampleRate;
}

void ensureBufferCapacity(juce::AudioBuffer<float>& buffer,
                          int minChannels,
                          std::int64_t currentValidSamples,
                          std::int64_t requiredSamples)
{
    const int targetChannels = std::max(buffer.getNumChannels(), std::max(1, minChannels));
    const std::int64_t clampedReq = std::max<std::int64_t>(1, std::min(requiredSamples, kMaxBufferSamples));
    if (buffer.getNumChannels() >= targetChannels &&
        static_cast<std::int64_t>(buffer.getNumSamples()) >= clampedReq)
    {
        return;
    }

    std::int64_t grownSamples = std::max<std::int64_t>(static_cast<std::int64_t>(buffer.getNumSamples()), 1024);
    while (grownSamples < clampedReq)
    {
        if (grownSamples >= kMaxBufferSamples / 2)
        {
            grownSamples = kMaxBufferSamples;
            break;
        }
        grownSamples *= 2;
    }
    grownSamples = std::max(grownSamples, clampedReq);

    juce::AudioBuffer<float> next(targetChannels, static_cast<int>(grownSamples));
    next.clear();

    const int copyChannels = std::min(buffer.getNumChannels(), targetChannels);
    const int copySamples = static_cast<int>(
        std::min<std::int64_t>(currentValidSamples, buffer.getNumSamples()));
    if (copySamples > 0)
    {
        for (int ch = 0; ch < copyChannels; ++ch)
            next.copyFrom(ch, 0, buffer, ch, 0, copySamples);
    }
    buffer = std::move(next);
}

juce::AudioBuffer<float> sliceExactBuffer(const juce::AudioBuffer<float>& src,
                                          std::int64_t startOffset,
                                          std::int64_t numSamples)
{
    const int channels = src.getNumChannels();
    if (channels <= 0 || numSamples <= 0 || startOffset < 0 ||
        startOffset >= static_cast<std::int64_t>(src.getNumSamples()))
    {
        return {};
    }
    const int count = static_cast<int>(
        std::min<std::int64_t>(numSamples, static_cast<std::int64_t>(src.getNumSamples()) - startOffset));
    juce::AudioBuffer<float> out(channels, count);
    for (int ch = 0; ch < channels; ++ch)
        out.copyFrom(ch, 0, src, ch, static_cast<int>(startOffset), count);
    return out;
}

bool readExactBytes(juce::InputStream& in, void* dest, size_t byteCount)
{
    if (byteCount == 0)
        return true;
    if (byteCount > static_cast<size_t>(std::numeric_limits<int>::max()))
        return false;
    return in.read(dest, static_cast<int>(byteCount)) == static_cast<int>(byteCount);
}

struct InFlightGuard
{
    std::atomic<int>& counter;
    explicit InFlightGuard(std::atomic<int>& c) noexcept : counter(c)
    {
        counter.fetch_add(1, std::memory_order_seq_cst);
    }
    ~InFlightGuard() noexcept
    {
        counter.fetch_sub(1, std::memory_order_seq_cst);
    }
};

} // namespace

MultiRegionCaptureManager::MultiRegionCaptureManager()
{
    descRing.resize(kDescRingCapacity);
    descFifo.setTotalSize(kDescRingCapacity);
    sampleRing.setSize(1, 1);
    sampleFifo.setTotalSize(1);
}

MultiRegionCaptureManager::~MultiRegionCaptureManager()
{
    state.store(CaptureState::Idle, std::memory_order_release);
    activePlaybackPtr.store(nullptr, std::memory_order_seq_cst);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
    while (audioInFlight.load(std::memory_order_seq_cst) > 0 &&
           std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::yield();
    }
    std::lock_guard<std::mutex> pubLock(publishMutex);
    currentSnapshot.reset();
    retiredSnapshots.clear();
}

void MultiRegionCaptureManager::setMaxCaptureSeconds(int seconds)
{
    const int clamped = std::max(1, std::min(seconds, 3600));
    maxCaptureSecondsConfig.store(clamped, std::memory_order_release);
    const double sr = captureSampleRateAtomic.load(std::memory_order_acquire);
    if (isValidSampleRate(sr))
        maxTotalCapturedSamples.store(static_cast<std::int64_t>(std::llround(sr * clamped)),
                                      std::memory_order_release);
}

void MultiRegionCaptureManager::prepare(double sampleRate,
                                        int numChannels,
                                        int maxBlockSize,
                                        int maxCaptureSeconds,
                                        double ringSeconds)
{
    if (!isValidSampleRate(sampleRate))
        return;

    const int safeChannels = juce::jlimit(1, kMaxChannels, numChannels);
    const int safeBlockSize = std::max(64, maxBlockSize);
    const int safeMaxSeconds = std::max(1, std::min(maxCaptureSeconds, 3600));
    const double safeRingSeconds = std::max(0.25, std::min(ringSeconds, 30.0));

    state.store(CaptureState::Idle, std::memory_order_release);
    shouldFinalizeFlag.store(false, std::memory_order_release);
    targetRangeActive.store(false, std::memory_order_release);
    activePlaybackPtr.store(nullptr, std::memory_order_seq_cst);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
    while (audioInFlight.load(std::memory_order_seq_cst) > 0 &&
           std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::yield();
    }

    bool shouldPublish = false;
    {
        std::lock_guard<std::mutex> lock(regionsMutex);

        if (!regions.empty() && isValidSampleRate(captureSampleRate) &&
            !juce::approximatelyEqual(captureSampleRate, sampleRate))
        {
            std::map<std::int64_t, CaptureRegion> resampledMap;
            for (auto& [key, region] : regions)
            {
                juce::ignoreUnused(key);
                if (region.validSamples <= 0)
                    continue;

                const double startSec = region.startSeconds();
                const auto exactRaw = sliceExactBuffer(region.rawAudio, 0, region.validSamples);
                if (exactRaw.getNumSamples() <= 0)
                    continue;

                CaptureRegion next;
                next.sampleRate = sampleRate;
                next.rawAudio = AudioResampler::resample(exactRaw, region.sampleRate, sampleRate);
                next.validSamples = next.rawAudio.getNumSamples();
                next.startSample = std::max<std::int64_t>(
                    0, static_cast<std::int64_t>(std::llround(startSec * sampleRate)));
                if (region.hasProcessedAudio())
                {
                    next.processedAudio = AudioResampler::resample(
                        region.processedAudio, region.sampleRate, sampleRate,
                        static_cast<int>(next.validSamples));
                }
                next.dirty = region.dirty;
                next.generation = ++nextRegionGeneration;
                if (next.validSamples > 0)
                    resampledMap[next.startSample] = std::move(next);
            }
            regions = std::move(resampledMap);
            contentRevision.fetch_add(1, std::memory_order_release);
        }

        shouldPublish = !regions.empty();
        captureSampleRate = sampleRate;
        captureSampleRateAtomic.store(sampleRate, std::memory_order_release);
        preparedChannels = safeChannels;
        maxCaptureSecondsConfig.store(safeMaxSeconds, std::memory_order_release);
        maxTotalCapturedSamples.store(
            static_cast<std::int64_t>(std::llround(sampleRate * safeMaxSeconds)),
            std::memory_order_release);

        const int ringSamples = std::max(
            safeBlockSize * 8,
            std::max(32768, static_cast<int>(std::llround(sampleRate * safeRingSeconds))));
        sampleRing.setSize(safeChannels, ringSamples);
        sampleRing.clear();
        sampleFifo.setTotalSize(ringSamples);
        sampleFifo.reset();

        descRing.assign(kDescRingCapacity, ChunkDesc{});
        descFifo.setTotalSize(kDescRingCapacity);
        descFifo.reset();

        audioExpectedHostPos.reset();
        audioFallbackCursor = 0;
        playbackReadPosition = 0;
        playbackReadPositionValid = false;
        drainNotified.store(false, std::memory_order_release);
    }

    reclaimRetiredSnapshots();
    if (shouldPublish)
        publishPlaybackSnapshot(sampleRate);
}

void MultiRegionCaptureManager::armCapture()
{
    drainCapturedChunks(nullptr);
    targetRangeActive.store(false, std::memory_order_release);
    lastArmWasTargetedRange.store(false, std::memory_order_release);
    shouldFinalizeFlag.store(false, std::memory_order_release);
    activeGeneration.fetch_add(1, std::memory_order_acq_rel);
    state.store(CaptureState::WaitingForAudio, std::memory_order_release);
}

bool MultiRegionCaptureManager::armCaptureRange(std::int64_t startSample, std::int64_t endSample)
{
    if (startSample < 0 || endSample <= startSample)
        return false;

    const double sr = captureSampleRateAtomic.load(std::memory_order_acquire);
    const std::int64_t maxSpan = maxTotalCapturedSamples.load(std::memory_order_acquire);
    const std::int64_t maxTimeline = maxTimelineSamplesForRate(sr);
    if (maxSpan > 0 && (endSample - startSample) > maxSpan)
        return false;
    if (maxTimeline > 0 && endSample > maxTimeline)
        return false;

    drainCapturedChunks(nullptr);
    targetStartSample.store(startSample, std::memory_order_release);
    targetEndSample.store(endSample, std::memory_order_release);
    targetRangeActive.store(true, std::memory_order_release);
    lastArmWasTargetedRange.store(true, std::memory_order_release);
    shouldFinalizeFlag.store(false, std::memory_order_release);
    activeGeneration.fetch_add(1, std::memory_order_acq_rel);
    state.store(CaptureState::WaitingForAudio, std::memory_order_release);
    return true;
}

std::optional<std::pair<std::int64_t, std::int64_t>>
MultiRegionCaptureManager::getArmedTargetRange() const noexcept
{
    if (!targetRangeActive.load(std::memory_order_acquire))
        return std::nullopt;
    const auto s = targetStartSample.load(std::memory_order_acquire);
    const auto e = targetEndSample.load(std::memory_order_acquire);
    if (s < 0 || e <= s)
        return std::nullopt;
    return std::make_pair(s, e);
}

void MultiRegionCaptureManager::stopCapture()
{
    targetRangeActive.store(false, std::memory_order_release);
    shouldFinalizeFlag.store(false, std::memory_order_release);
    activeGeneration.fetch_add(1, std::memory_order_acq_rel);
    state.store(CaptureState::Idle, std::memory_order_release);
    drainCapturedChunks(nullptr);
}

void MultiRegionCaptureManager::writeToFifoAudioThread(const juce::AudioBuffer<float>& input,
                                                       int srcOffset,
                                                       int numSamples,
                                                       std::int64_t hostStartSample,
                                                       std::uint64_t gen) noexcept
{
    if (numSamples <= 0 || srcOffset < 0 || srcOffset + numSamples > input.getNumSamples())
        return;

    if (sampleFifo.getFreeSpace() < numSamples || descFifo.getFreeSpace() < 1)
    {
        droppedBlocks.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    int start1 = 0, size1 = 0, start2 = 0, size2 = 0;
    sampleFifo.prepareToWrite(numSamples, start1, size1, start2, size2);
    if (size1 + size2 < numSamples)
    {
        droppedBlocks.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    const int ringChannels = sampleRing.getNumChannels();
    const int copyChannels = std::min(input.getNumChannels(), ringChannels);
    for (int ch = 0; ch < copyChannels; ++ch)
    {
        if (size1 > 0)
            sampleRing.copyFrom(ch, start1, input, ch, srcOffset, size1);
        if (size2 > 0)
            sampleRing.copyFrom(ch, start2, input, ch, srcOffset + size1, size2);
    }
    for (int ch = copyChannels; ch < ringChannels; ++ch)
    {
        if (size1 > 0)
            sampleRing.clear(ch, start1, size1);
        if (size2 > 0)
            sampleRing.clear(ch, start2, size2);
    }
    sampleFifo.finishedWrite(size1 + size2);

    int dStart1 = 0, dSize1 = 0, dStart2 = 0, dSize2 = 0;
    descFifo.prepareToWrite(1, dStart1, dSize1, dStart2, dSize2);
    if (dSize1 > 0)
    {
        descRing[static_cast<size_t>(dStart1)] = ChunkDesc{hostStartSample, numSamples, copyChannels, gen};
        descFifo.finishedWrite(1);
        drainNotified.store(true, std::memory_order_release);
    }
}

void MultiRegionCaptureManager::processCaptureBlock(
    const juce::AudioBuffer<float>& input,
    bool hostIsPlaying,
    std::optional<std::int64_t> hostSamplePosition) noexcept
{
    const auto curState = state.load(std::memory_order_acquire);
    if (curState != CaptureState::WaitingForAudio && curState != CaptureState::Capturing)
        return;

    const auto gen = activeGeneration.load(std::memory_order_acquire);
    if (gen != audioObservedGeneration)
    {
        audioObservedGeneration = gen;
        audioExpectedHostPos.reset();
        audioFallbackCursor = targetRangeActive.load(std::memory_order_acquire)
                                  ? targetStartSample.load(std::memory_order_acquire)
                                  : 0;
    }

    if (!hostIsPlaying)
    {
        if (curState == CaptureState::Capturing)
            shouldFinalizeFlag.store(true, std::memory_order_release);
        return;
    }

    const int numSamples = input.getNumSamples();
    if (numSamples <= 0)
        return;

    if (targetRangeActive.load(std::memory_order_acquire))
    {
        const std::int64_t rangeStart = targetStartSample.load(std::memory_order_acquire);
        const std::int64_t rangeEnd = targetEndSample.load(std::memory_order_acquire);
        std::int64_t blockStart = 0;
        if (hostSamplePosition.has_value())
        {
            blockStart = *hostSamplePosition;
            if (audioExpectedHostPos.has_value() &&
                std::llabs(blockStart - *audioExpectedHostPos) <= 1)
            {
                blockStart = *audioExpectedHostPos;
            }
        }
        else
        {
            blockStart = audioFallbackCursor;
        }
        const std::int64_t blockEnd = blockStart + numSamples;
        audioExpectedHostPos = blockEnd;
        audioFallbackCursor = blockEnd;

        const std::int64_t clipStart = std::max<std::int64_t>({0, rangeStart, blockStart});
        const std::int64_t clipEnd = std::min(rangeEnd, blockEnd);
        if (clipEnd > clipStart)
        {
            if (curState == CaptureState::WaitingForAudio)
                state.store(CaptureState::Capturing, std::memory_order_release);

            const int srcOffset = static_cast<int>(clipStart - blockStart);
            const int sliceLen = static_cast<int>(clipEnd - clipStart);
            writeToFifoAudioThread(input, srcOffset, sliceLen, clipStart, gen);
        }

        if (state.load(std::memory_order_acquire) == CaptureState::Capturing && blockEnd >= rangeEnd)
            shouldFinalizeFlag.store(true, std::memory_order_release);
        return;
    }

    // Unbounded multi-region capture: accept timeline jumps and non-contiguous items
    // cleanly without padding silence across gaps or halting capture.
    std::int64_t blockStart = 0;
    if (hostSamplePosition.has_value())
    {
        blockStart = *hostSamplePosition;
        if (audioExpectedHostPos.has_value() &&
            std::llabs(blockStart - *audioExpectedHostPos) <= 1)
        {
            blockStart = *audioExpectedHostPos;
        }
    }
    else
    {
        blockStart = audioFallbackCursor;
    }

    const std::int64_t blockEnd = blockStart + numSamples;
    audioExpectedHostPos = blockEnd;
    audioFallbackCursor = blockEnd;

    if (blockEnd <= 0)
        return;

    const std::int64_t clippedStart = std::max<std::int64_t>(0, blockStart);
    const int srcOffset = static_cast<int>(clippedStart - blockStart);
    const int sliceLen = static_cast<int>(blockEnd - clippedStart);
    if (sliceLen <= 0)
        return;

    if (curState == CaptureState::WaitingForAudio)
        state.store(CaptureState::Capturing, std::memory_order_release);

    writeToFifoAudioThread(input, srcOffset, sliceLen, clippedStart, gen);
}

bool MultiRegionCaptureManager::finalizeCapture() noexcept
{
    CaptureState expected = CaptureState::Capturing;
    if (!state.compare_exchange_strong(expected, CaptureState::Complete,
                                       std::memory_order_acq_rel,
                                       std::memory_order_acquire))
    {
        return false;
    }
    shouldFinalizeFlag.store(false, std::memory_order_release);
    targetRangeActive.store(false, std::memory_order_release);
    return true;
}

bool MultiRegionCaptureManager::processPlaybackBlock(
    const juce::AudioBuffer<float>& input,
    juce::AudioBuffer<float>& output,
    const juce::AudioPlayHead::PositionInfo* posInfo) noexcept
{
    InFlightGuard guard(audioInFlight);
    const auto* snap = activePlaybackPtr.load(std::memory_order_seq_cst);
    if (snap == nullptr || snap->slices.empty() || !isValidSampleRate(snap->sampleRate))
    {
        playbackReadPositionValid = false;
        return false;
    }

    const int numSamples = output.getNumSamples();
    const int numChannels = output.getNumChannels();
    if (numSamples <= 0 || numChannels <= 0 || input.getNumSamples() < numSamples)
        return false;

    std::int64_t hostPos = 0;
    bool haveHostPos = false;
    if (posInfo != nullptr)
    {
        if (auto time = posInfo->getTimeInSamples())
        {
            hostPos = *time;
            haveHostPos = true;
        }
        else if (auto seconds = posInfo->getTimeInSeconds())
        {
            hostPos = static_cast<std::int64_t>(std::llround(*seconds * snap->sampleRate));
            haveHostPos = true;
        }
    }

    const bool hostPlaying = posInfo != nullptr && posInfo->getIsPlaying();
    std::int64_t posSamples = 0;
    if (!hostPlaying)
    {
        posSamples = haveHostPos ? hostPos : (playbackReadPositionValid ? playbackReadPosition : 0);
        playbackReadPositionValid = false;
    }
    else
    {
        if (!haveHostPos)
            posSamples = playbackReadPositionValid ? playbackReadPosition : 0;
        else if (!playbackReadPositionValid || std::llabs(hostPos - playbackReadPosition) > 1)
            posSamples = hostPos;
        else
            posSamples = playbackReadPosition;
        playbackReadPosition = posSamples + numSamples;
        playbackReadPositionValid = true;
    }

    const std::int64_t blockStart = posSamples;
    const std::int64_t blockEnd = posSamples + numSamples;

    // Locate first slice whose endSample > blockStart.
    auto it = std::lower_bound(
        snap->slices.begin(), snap->slices.end(), blockStart,
        [](const PlaybackSlice& slice, std::int64_t target) {
            return slice.endSample <= target;
        });
    if (it == snap->slices.end() || it->startSample >= blockEnd)
        return false;

    // Start with dry input so gaps and non-covered portions of a straddling block pass through untouched.
    const int inChannels = std::min(numChannels, input.getNumChannels());
    for (int ch = 0; ch < inChannels; ++ch)
        output.copyFrom(ch, 0, input, ch, 0, numSamples);
    for (int ch = inChannels; ch < numChannels; ++ch)
        output.clear(ch, 0, numSamples);

    bool playedAny = false;
    for (; it != snap->slices.end() && it->startSample < blockEnd; ++it)
    {
        const std::int64_t ovStart = std::max(blockStart, it->startSample);
        const std::int64_t ovEnd = std::min(blockEnd, it->endSample);
        const std::int64_t ovLen = ovEnd - ovStart;
        if (ovLen <= 0 || it->audio.getNumSamples() <= 0 || it->audio.getNumChannels() <= 0)
            continue;

        const std::int64_t sliceLen = it->endSample - it->startSample;
        const bool useEdgeFade = sliceLen >= kMinSamplesForEdgeFade;
        const int sliceChannels = it->audio.getNumChannels();

        for (std::int64_t s = ovStart; s < ovEnd; ++s)
        {
            const int dstIdx = static_cast<int>(s - blockStart);
            const std::int64_t srcOffset = s - it->startSample;
            if (srcOffset < 0 || srcOffset >= it->audio.getNumSamples())
                continue;
            const int srcIdx = static_cast<int>(srcOffset);

            float gain = 1.0f;
            if (useEdgeFade)
            {
                if (srcOffset < kEdgeFadeSamples)
                    gain = static_cast<float>(srcOffset + 1) / static_cast<float>(kEdgeFadeSamples);
                else if (sliceLen - 1 - srcOffset < kEdgeFadeSamples)
                    gain = static_cast<float>(sliceLen - srcOffset) / static_cast<float>(kEdgeFadeSamples);
            }

            for (int ch = 0; ch < numChannels; ++ch)
            {
                const int srcCh = std::min(ch, sliceChannels - 1);
                const float wet = it->audio.getSample(srcCh, srcIdx);
                const float dry = output.getSample(ch, dstIdx);
                output.setSample(ch, dstIdx, dry + gain * (wet - dry));
            }
        }
        playedAny = true;
    }

    return playedAny;
}

void MultiRegionCaptureManager::drainFifoLocked(std::vector<DrainedChunk>* outChunks,
                                                bool discardAll)
{
    const auto currentGen = activeGeneration.load(std::memory_order_acquire);
    while (descFifo.getNumReady() > 0)
    {
        int dStart1 = 0, dSize1 = 0, dStart2 = 0, dSize2 = 0;
        descFifo.prepareToRead(1, dStart1, dSize1, dStart2, dSize2);
        if (dSize1 <= 0)
            break;

        const ChunkDesc desc = descRing[static_cast<size_t>(dStart1)];
        descFifo.finishedRead(1);

        if (desc.numSamples <= 0)
            continue;

        int sStart1 = 0, sSize1 = 0, sStart2 = 0, sSize2 = 0;
        sampleFifo.prepareToRead(desc.numSamples, sStart1, sSize1, sStart2, sSize2);
        const int readTotal = sSize1 + sSize2;
        if (readTotal <= 0)
            continue;

        const bool keep = !discardAll && desc.generation == currentGen;
        if (keep)
        {
            const int chCount = juce::jlimit(1, sampleRing.getNumChannels(),
                                             desc.numChannels > 0 ? desc.numChannels : sampleRing.getNumChannels());
            juce::AudioBuffer<float> chunk(chCount, readTotal);
            for (int ch = 0; ch < chCount; ++ch)
            {
                if (sSize1 > 0)
                    chunk.copyFrom(ch, 0, sampleRing, ch, sStart1, sSize1);
                if (sSize2 > 0)
                    chunk.copyFrom(ch, sSize1, sampleRing, ch, sStart2, sSize2);
            }
            sampleFifo.finishedRead(readTotal);

            if (ingestSamplesLocked(desc.hostStartSample, chunk, captureSampleRate, /*markDirty=*/true) &&
                outChunks != nullptr)
            {
                outChunks->push_back(DrainedChunk{desc.hostStartSample, std::move(chunk), captureSampleRate});
            }
        }
        else
        {
            sampleFifo.finishedRead(readTotal);
        }
    }
}

int MultiRegionCaptureManager::drainCapturedChunks(std::vector<DrainedChunk>* outChunks)
{
    std::lock_guard<std::mutex> lock(regionsMutex);
    const size_t before = outChunks != nullptr ? outChunks->size() : 0;
    const auto prevRev = contentRevision.load(std::memory_order_relaxed);
    drainFifoLocked(outChunks, /*discardAll=*/false);
    if (outChunks != nullptr)
        return static_cast<int>(outChunks->size() - before);
    return contentRevision.load(std::memory_order_relaxed) != prevRev ? 1 : 0;
}

std::int64_t MultiRegionCaptureManager::computeTotalSamplesLocked() const noexcept
{
    std::int64_t total = 0;
    for (const auto& [key, r] : regions)
    {
        juce::ignoreUnused(key);
        total += r.validSamples;
    }
    return total;
}

bool MultiRegionCaptureManager::ingestSamplesLocked(std::int64_t hostStartSample,
                                                    const juce::AudioBuffer<float>& audio,
                                                    double sampleRate,
                                                    bool markDirty)
{
    if (hostStartSample < 0 || audio.getNumSamples() <= 0 || audio.getNumChannels() <= 0 ||
        !isValidSampleRate(sampleRate))
    {
        return false;
    }

    const std::int64_t maxTimeline = maxTimelineSamplesForRate(sampleRate);
    if (maxTimeline > 0 && hostStartSample >= maxTimeline)
        return false;

    juce::AudioBuffer<float> working;
    const juce::AudioBuffer<float>* src = &audio;
    if (isValidSampleRate(captureSampleRate) && !juce::approximatelyEqual(sampleRate, captureSampleRate))
    {
        const double startSec = static_cast<double>(hostStartSample) / sampleRate;
        working = AudioResampler::resample(audio, sampleRate, captureSampleRate);
        hostStartSample = std::max<std::int64_t>(
            0, static_cast<std::int64_t>(std::llround(startSec * captureSampleRate)));
        src = &working;
    }
    if (src->getNumSamples() <= 0)
        return false;

    const double effectiveRate = isValidSampleRate(captureSampleRate) ? captureSampleRate : sampleRate;
    const std::int64_t maxTotal = maxTotalCapturedSamples.load(std::memory_order_acquire);
    const std::int64_t newStart = hostStartSample;
    std::int64_t newLen = src->getNumSamples();
    if (maxTimeline > 0 && newStart + newLen > maxTimeline)
        newLen = maxTimeline - newStart;
    if (newLen <= 0)
        return false;
    const std::int64_t newEnd = newStart + newLen;

    // Gather all existing regions that overlap or touch [newStart, newEnd].
    std::vector<std::int64_t> overlappingKeys;
    std::int64_t overlappedOldSamples = 0;
    for (auto it = regions.begin(); it != regions.end(); ++it)
    {
        const auto& r = it->second;
        if (r.startSample <= newEnd && r.endSample() >= newStart)
        {
            overlappingKeys.push_back(it->first);
            const std::int64_t ovS = std::max(r.startSample, newStart);
            const std::int64_t ovE = std::min(r.endSample(), newEnd);
            if (ovE > ovS)
                overlappedOldSamples += (ovE - ovS);
        }
        else if (r.startSample > newEnd)
        {
            break;
        }
    }

    const std::int64_t addedSamples = newLen - overlappedOldSamples;
    if (maxTotal > 0 && computeTotalSamplesLocked() + addedSamples > maxTotal)
        return false;

    // Fast path: exact contiguous append to a single existing region.
    if (overlappingKeys.size() == 1)
    {
        auto it = regions.find(overlappingKeys[0]);
        if (it != regions.end() && it->second.endSample() == newStart)
        {
            auto& existing = it->second;
            const std::int64_t prevValid = existing.validSamples;
            const std::int64_t nextLen = prevValid + newLen;
            ensureBufferCapacity(existing.rawAudio, src->getNumChannels(), prevValid, nextLen);
            for (int ch = 0; ch < existing.rawAudio.getNumChannels(); ++ch)
            {
                const int srcCh = std::min(ch, src->getNumChannels() - 1);
                existing.rawAudio.copyFrom(ch, static_cast<int>(prevValid),
                                           *src, srcCh, 0, static_cast<int>(newLen));
            }
            existing.validSamples = nextLen;
            if (existing.hasProcessedAudio())
            {
                ensureBufferCapacity(
                    existing.processedAudio, src->getNumChannels(),
                    std::min<std::int64_t>(existing.processedAudio.getNumSamples(), prevValid),
                    nextLen);
                for (int ch = 0; ch < existing.processedAudio.getNumChannels(); ++ch)
                {
                    const int srcCh = std::min(ch, src->getNumChannels() - 1);
                    existing.processedAudio.copyFrom(ch, static_cast<int>(prevValid),
                                                     *src, srcCh, 0, static_cast<int>(newLen));
                }
            }
            if (markDirty)
                existing.dirty = true;
            existing.generation = ++nextRegionGeneration;
            contentRevision.fetch_add(1, std::memory_order_release);
            return true;
        }
    }

    // Disjoint new region: allocate only this region's samples (zero gap silence).
    if (overlappingKeys.empty())
    {
        CaptureRegion region;
        region.startSample = newStart;
        region.sampleRate = effectiveRate;
        ensureBufferCapacity(region.rawAudio, src->getNumChannels(), 0, newLen);
        for (int ch = 0; ch < src->getNumChannels(); ++ch)
            region.rawAudio.copyFrom(ch, 0, *src, ch, 0, static_cast<int>(newLen));
        region.validSamples = newLen;
        region.dirty = markDirty;
        region.generation = ++nextRegionGeneration;
        regions[newStart] = std::move(region);
        contentRevision.fetch_add(1, std::memory_order_release);
        return true;
    }

    // Overlap / punch-in / bridge merge path: coalesce overlapping regions, preserving
    // untouched prefix/suffix raw and processed audio while overwriting [newStart, newEnd).
    std::int64_t mergedStart = newStart;
    std::int64_t mergedEnd = newEnd;
    int mergedChannels = src->getNumChannels();
    bool anyHasProcessed = false;
    bool anyWasDirty = markDirty;
    for (const auto key : overlappingKeys)
    {
        const auto& r = regions[key];
        mergedStart = std::min(mergedStart, r.startSample);
        mergedEnd = std::max(mergedEnd, r.endSample());
        mergedChannels = std::max(mergedChannels, r.rawAudio.getNumChannels());
        if (r.hasProcessedAudio())
        {
            anyHasProcessed = true;
            mergedChannels = std::max(mergedChannels, r.processedAudio.getNumChannels());
        }
        anyWasDirty = anyWasDirty || r.dirty;
    }

    const std::int64_t mergedLen = mergedEnd - mergedStart;
    if (mergedLen <= 0 || mergedLen > kMaxBufferSamples)
        return false;

    CaptureRegion merged;
    merged.startSample = mergedStart;
    merged.sampleRate = effectiveRate;
    merged.rawAudio.setSize(mergedChannels, static_cast<int>(mergedLen));
    merged.rawAudio.clear();
    merged.validSamples = mergedLen;

    if (anyHasProcessed)
    {
        merged.processedAudio.setSize(mergedChannels, static_cast<int>(mergedLen));
        merged.processedAudio.clear();
    }

    for (const auto key : overlappingKeys)
    {
        const auto& r = regions[key];
        const int dstOffset = static_cast<int>(r.startSample - mergedStart);
        const int copyLen = static_cast<int>(std::min<std::int64_t>(r.validSamples, r.rawAudio.getNumSamples()));
        if (copyLen > 0)
        {
            for (int ch = 0; ch < mergedChannels; ++ch)
            {
                const int srcCh = std::min(ch, r.rawAudio.getNumChannels() - 1);
                merged.rawAudio.copyFrom(ch, dstOffset, r.rawAudio, srcCh, 0, copyLen);
            }
        }
        if (anyHasProcessed)
        {
            const auto& pSrc = r.hasProcessedAudio() ? r.processedAudio : r.rawAudio;
            const int pLen = static_cast<int>(std::min<std::int64_t>(r.validSamples, pSrc.getNumSamples()));
            if (pLen > 0)
            {
                for (int ch = 0; ch < mergedChannels; ++ch)
                {
                    const int srcCh = std::min(ch, pSrc.getNumChannels() - 1);
                    merged.processedAudio.copyFrom(ch, dstOffset, pSrc, srcCh, 0, pLen);
                }
            }
        }
    }

    // Overwrite [newStart, newEnd) with the new capture samples.
    const int punchOffset = static_cast<int>(newStart - mergedStart);
    for (int ch = 0; ch < mergedChannels; ++ch)
    {
        const int srcCh = std::min(ch, src->getNumChannels() - 1);
        merged.rawAudio.copyFrom(ch, punchOffset, *src, srcCh, 0, static_cast<int>(newLen));
        if (anyHasProcessed)
            merged.processedAudio.copyFrom(ch, punchOffset, *src, srcCh, 0, static_cast<int>(newLen));
    }

    for (const auto key : overlappingKeys)
        regions.erase(key);

    merged.dirty = anyWasDirty;
    merged.generation = ++nextRegionGeneration;
    regions[mergedStart] = std::move(merged);
    contentRevision.fetch_add(1, std::memory_order_release);
    return true;
}

bool MultiRegionCaptureManager::ingestRegionAudio(std::int64_t startSample,
                                                  const juce::AudioBuffer<float>& audio,
                                                  double sampleRate,
                                                  bool markDirty)
{
    std::lock_guard<std::mutex> lock(regionsMutex);
    return ingestSamplesLocked(startSample, audio, sampleRate, markDirty);
}

std::vector<DirtyRegionWorkItem> MultiRegionCaptureManager::getDirtyRegions(double minSecondsToKeep)
{
    std::lock_guard<std::mutex> lock(regionsMutex);
    std::vector<DirtyRegionWorkItem> out;
    for (auto it = regions.begin(); it != regions.end();)
    {
        auto& r = it->second;
        if (!r.dirty)
        {
            ++it;
            continue;
        }
        const std::int64_t minSamples =
            minSecondsToKeep > 0.0
                ? static_cast<std::int64_t>(std::llround(minSecondsToKeep * r.sampleRate))
                : 0;
        if (r.validSamples < minSamples && !r.hasProcessedAudio())
        {
            it = regions.erase(it);
            contentRevision.fetch_add(1, std::memory_order_release);
            continue;
        }
        auto rawCopy = sliceExactBuffer(r.rawAudio, 0, r.validSamples);
        if (rawCopy.getNumSamples() > 0)
        {
            out.push_back(DirtyRegionWorkItem{
                r.startSample, r.endSample(), r.sampleRate, r.generation, std::move(rawCopy)});
        }
        ++it;
    }
    return out;
}

bool MultiRegionCaptureManager::markRegionClean(std::int64_t startSample,
                                                std::uint64_t expectedGeneration)
{
    std::lock_guard<std::mutex> lock(regionsMutex);
    const auto it = regions.find(startSample);
    if (it == regions.end() || it->second.generation != expectedGeneration)
        return false;
    it->second.dirty = false;
    contentRevision.fetch_add(1, std::memory_order_release);
    return true;
}

int MultiRegionCaptureManager::markRangeDirty(std::int64_t startSample, std::int64_t endSample)
{
    if (startSample < 0 || endSample <= startSample)
        return 0;
    std::lock_guard<std::mutex> lock(regionsMutex);
    int marked = 0;
    for (auto& [key, r] : regions)
    {
        juce::ignoreUnused(key);
        if (r.startSample < endSample && r.endSample() > startSample)
        {
            r.dirty = true;
            r.generation = ++nextRegionGeneration;
            ++marked;
        }
    }
    if (marked > 0)
        contentRevision.fetch_add(1, std::memory_order_release);
    return marked;
}

bool MultiRegionCaptureManager::hasRegionIntersecting(std::int64_t startSample,
                                                      std::int64_t endSample) const
{
    if (startSample < 0 || endSample <= startSample)
        return false;
    std::lock_guard<std::mutex> lock(regionsMutex);
    for (const auto& [key, r] : regions)
    {
        juce::ignoreUnused(key);
        if (r.startSample < endSample && r.endSample() > startSample)
            return true;
        if (r.startSample >= endSample)
            break;
    }
    return false;
}

bool MultiRegionCaptureManager::setRegionProcessedAudio(std::int64_t startSample,
                                                        const juce::AudioBuffer<float>& processed,
                                                        double processedRate)
{
    if (processed.getNumSamples() <= 0 || processed.getNumChannels() <= 0 ||
        !isValidSampleRate(processedRate))
    {
        return false;
    }
    std::lock_guard<std::mutex> lock(regionsMutex);
    auto it = regions.find(startSample);
    if (it == regions.end() || it->second.validSamples <= 0)
        return false;
    auto& r = it->second;
    if (juce::approximatelyEqual(processedRate, r.sampleRate) &&
        processed.getNumSamples() == static_cast<int>(r.validSamples))
    {
        r.processedAudio.makeCopyOf(processed);
    }
    else
    {
        r.processedAudio = AudioResampler::resample(
            processed, processedRate, r.sampleRate, static_cast<int>(r.validSamples));
    }
    contentRevision.fetch_add(1, std::memory_order_release);
    return true;
}

void MultiRegionCaptureManager::syncProcessedAudioFromProject(const Project& project)
{
    const auto& audio = project.getAudioData();
    const auto& waveform = project.getPlaybackBuffer();
    if (waveform.getNumSamples() <= 0 || waveform.getNumChannels() <= 0 || audio.sampleRate <= 0)
        return;

    const double projRate = static_cast<double>(audio.sampleRate);
    const std::int64_t projSamples = waveform.getNumSamples();

    std::lock_guard<std::mutex> lock(regionsMutex);
    bool anyUpdated = false;
    for (auto& [key, r] : regions)
    {
        juce::ignoreUnused(key);
        if (r.validSamples <= 0 || !isValidSampleRate(r.sampleRate))
            continue;
        const std::int64_t pStart = std::max<std::int64_t>(
            0, static_cast<std::int64_t>(std::llround(r.startSeconds() * projRate)));
        const std::int64_t pEnd = std::min<std::int64_t>(
            projSamples, static_cast<std::int64_t>(std::llround(r.endSeconds() * projRate)));
        if (pEnd <= pStart)
            continue;
        const auto slice = sliceExactBuffer(waveform, pStart, pEnd - pStart);
        if (slice.getNumSamples() <= 0)
            continue;
        if (juce::approximatelyEqual(projRate, r.sampleRate) &&
            slice.getNumSamples() == static_cast<int>(r.validSamples))
        {
            r.processedAudio.makeCopyOf(slice);
        }
        else
        {
            r.processedAudio = AudioResampler::resample(
                slice, projRate, r.sampleRate, static_cast<int>(r.validSamples));
        }
        anyUpdated = true;
    }
    if (anyUpdated)
        contentRevision.fetch_add(1, std::memory_order_release);
}

void MultiRegionCaptureManager::publishPlaybackSnapshot(double hostSampleRate)
{
    if (!isValidSampleRate(hostSampleRate))
        return;

    std::shared_ptr<SparsePlaybackTimeline> next;
    {
        std::lock_guard<std::mutex> lock(regionsMutex);
        if (!regions.empty())
        {
            next = std::make_shared<SparsePlaybackTimeline>();
            next->sampleRate = hostSampleRate;
            next->slices.reserve(regions.size());
            for (const auto& [key, r] : regions)
            {
                juce::ignoreUnused(key);
                if (r.validSamples <= 0 || !isValidSampleRate(r.sampleRate))
                    continue;
                const auto src = r.hasProcessedAudio()
                                     ? sliceExactBuffer(r.processedAudio, 0,
                                                        std::min<std::int64_t>(r.validSamples,
                                                                               r.processedAudio.getNumSamples()))
                                     : sliceExactBuffer(r.rawAudio, 0, r.validSamples);
                if (src.getNumSamples() <= 0)
                    continue;
                const double startSec = r.startSeconds();
                juce::AudioBuffer<float> hostBuf =
                    juce::approximatelyEqual(r.sampleRate, hostSampleRate)
                        ? src
                        : AudioResampler::resample(src, r.sampleRate, hostSampleRate);
                if (hostBuf.getNumSamples() <= 0)
                    continue;
                const std::int64_t s0 = std::max<std::int64_t>(
                    0, static_cast<std::int64_t>(std::llround(startSec * hostSampleRate)));
                const std::int64_t s1 = s0 + hostBuf.getNumSamples();
                if (!next->slices.empty() && s0 < next->slices.back().endSample)
                    continue;
                next->slices.push_back(PlaybackSlice{s0, s1, std::move(hostBuf)});
            }
            if (next->slices.empty())
                next.reset();
        }
    }

    std::lock_guard<std::mutex> pubLock(publishMutex);
    if (currentSnapshot)
        retiredSnapshots.push_back(std::move(currentSnapshot));
    currentSnapshot = std::move(next);
    activePlaybackPtr.store(currentSnapshot.get(), std::memory_order_seq_cst);
    if (audioInFlight.load(std::memory_order_seq_cst) == 0)
        retiredSnapshots.clear();
}

void MultiRegionCaptureManager::reclaimRetiredSnapshots()
{
    std::lock_guard<std::mutex> pubLock(publishMutex);
    if (audioInFlight.load(std::memory_order_seq_cst) == 0)
        retiredSnapshots.clear();
}

std::vector<RegionSnapshot> MultiRegionCaptureManager::getRegionSnapshots() const
{
    std::lock_guard<std::mutex> lock(regionsMutex);
    std::vector<RegionSnapshot> out;
    out.reserve(regions.size());
    for (const auto& [key, r] : regions)
    {
        juce::ignoreUnused(key);
        out.push_back(RegionSnapshot{
            r.startSample,
            r.endSample(),
            r.startSeconds(),
            r.endSeconds(),
            r.sampleRate,
            r.dirty,
            r.hasProcessedAudio(),
            r.generation
        });
    }
    return out;
}

size_t MultiRegionCaptureManager::getRegionCount() const
{
    std::lock_guard<std::mutex> lock(regionsMutex);
    return regions.size();
}

std::vector<std::pair<double, double>> MultiRegionCaptureManager::getPlaybackRegionRangesSeconds() const
{
    std::lock_guard<std::mutex> lock(regionsMutex);
    std::vector<std::pair<double, double>> ranges;
    ranges.reserve(regions.size());
    for (const auto& [key, r] : regions)
    {
        juce::ignoreUnused(key);
        if (r.validSamples > 0 && r.sampleRate > 0.0)
            ranges.emplace_back(r.startSeconds(), r.endSeconds());
    }
    return ranges;
}

std::int64_t MultiRegionCaptureManager::getTotalCapturedSamples() const
{
    std::lock_guard<std::mutex> lock(regionsMutex);
    return computeTotalSamplesLocked();
}

void MultiRegionCaptureManager::clearAllRegions()
{
    {
        std::lock_guard<std::mutex> lock(regionsMutex);
        drainFifoLocked(nullptr, /*discardAll=*/true);
        regions.clear();
        contentRevision.fetch_add(1, std::memory_order_release);
    }
    std::lock_guard<std::mutex> pubLock(publishMutex);
    if (currentSnapshot)
        retiredSnapshots.push_back(std::move(currentSnapshot));
    activePlaybackPtr.store(nullptr, std::memory_order_seq_cst);
    if (audioInFlight.load(std::memory_order_seq_cst) == 0)
        retiredSnapshots.clear();
}

bool MultiRegionCaptureManager::serializeRegions(juce::OutputStream& out) const
{
    std::lock_guard<std::mutex> lock(regionsMutex);
    if (regions.size() > static_cast<size_t>(kMaxSerializedRegions))
        return false;

    if (!out.writeInt(static_cast<int>(kMultiRegionCaptureMagic)) ||
        !out.writeInt(kMultiRegionCaptureVersion) ||
        !out.writeInt(static_cast<int>(regions.size())))
    {
        return false;
    }

    for (const auto& [key, r] : regions)
    {
        juce::ignoreUnused(key);
        if (r.validSamples <= 0 || r.validSamples > kMaxBufferSamples ||
            !isValidSampleRate(r.sampleRate))
            return false;

        const int rawCh = juce::jlimit(1, kMaxChannels, r.rawAudio.getNumChannels());
        const int numSamples = static_cast<int>(r.validSamples);
        const bool hasProc = r.hasProcessedAudio() &&
                             r.processedAudio.getNumSamples() >= numSamples;
        const int procCh = hasProc ? juce::jlimit(1, kMaxChannels, r.processedAudio.getNumChannels()) : 0;

        if (!out.writeInt64(r.startSample) ||
            !out.writeDouble(r.sampleRate) ||
            !out.writeInt(rawCh) ||
            !out.writeInt(numSamples) ||
            !out.writeBool(r.dirty) ||
            !out.writeInt64(static_cast<juce::int64>(r.generation)) ||
            !out.writeBool(hasProc) ||
            !out.writeInt(procCh))
        {
            return false;
        }

        const size_t planeBytes = static_cast<size_t>(numSamples) * sizeof(float);
        for (int ch = 0; ch < rawCh; ++ch)
            if (!out.write(r.rawAudio.getReadPointer(ch), planeBytes))
                return false;

        if (hasProc)
        {
            for (int ch = 0; ch < procCh; ++ch)
                if (!out.write(r.processedAudio.getReadPointer(ch), planeBytes))
                    return false;
        }
    }
    return true;
}

bool MultiRegionCaptureManager::deserializeRegions(juce::InputStream& in)
{
    if (in.getNumBytesRemaining() < 12)
        return false;
    if (static_cast<std::uint32_t>(in.readInt()) != kMultiRegionCaptureMagic)
        return false;
    if (in.readInt() != kMultiRegionCaptureVersion)
        return false;

    const int count = in.readInt();
    if (count < 0 || count > static_cast<int>(kMaxSerializedRegions))
        return false;

    const std::int64_t maxTotal = maxTotalCapturedSamples.load(std::memory_order_acquire);
    std::int64_t runningTotal = 0;
    std::int64_t prevEnd = -1;
    std::uint64_t maxGen = 0;
    std::map<std::int64_t, CaptureRegion> parsed;

    for (int i = 0; i < count; ++i)
    {
        if (in.getNumBytesRemaining() < 38)
            return false;

        const std::int64_t startSample = in.readInt64();
        const double sampleRate = in.readDouble();
        const int rawCh = in.readInt();
        const int numSamples = in.readInt();
        const bool dirty = in.readBool();
        const auto genRaw = in.readInt64();
        const bool hasProc = in.readBool();
        const int procCh = in.readInt();

        if (startSample < 0 || !isValidSampleRate(sampleRate) ||
            rawCh < 1 || rawCh > kMaxChannels ||
            numSamples < 1 || numSamples > static_cast<int>(kMaxBufferSamples) ||
            genRaw < 0 ||
            (hasProc && (procCh < 1 || procCh > kMaxChannels)) ||
            (!hasProc && procCh != 0))
        {
            return false;
        }

        const std::int64_t maxTimeline = maxTimelineSamplesForRate(sampleRate);
        if (maxTimeline > 0 && (startSample >= maxTimeline || startSample + numSamples > maxTimeline))
            return false;
        if (startSample < prevEnd)
            return false;
        if (maxTotal > 0 && runningTotal + numSamples > maxTotal)
            return false;

        const std::uint64_t totalPlanes = static_cast<std::uint64_t>(rawCh) +
                                          (hasProc ? static_cast<std::uint64_t>(procCh) : 0ull);
        const std::uint64_t planeBytes64 = static_cast<std::uint64_t>(numSamples) * sizeof(float);
        if (totalPlanes > static_cast<std::uint64_t>(std::numeric_limits<juce::int64>::max()) / planeBytes64)
            return false;
        const juce::int64 neededBytes = static_cast<juce::int64>(totalPlanes * planeBytes64);
        if (in.getNumBytesRemaining() < neededBytes)
            return false;

        CaptureRegion region;
        region.startSample = startSample;
        region.sampleRate = sampleRate;
        region.validSamples = numSamples;
        region.dirty = dirty;
        region.generation = static_cast<std::uint64_t>(genRaw);
        region.rawAudio.setSize(rawCh, numSamples);
        for (int ch = 0; ch < rawCh; ++ch)
            if (!readExactBytes(in, region.rawAudio.getWritePointer(ch), static_cast<size_t>(planeBytes64)))
                return false;

        if (hasProc)
        {
            region.processedAudio.setSize(procCh, numSamples);
            for (int ch = 0; ch < procCh; ++ch)
                if (!readExactBytes(in, region.processedAudio.getWritePointer(ch), static_cast<size_t>(planeBytes64)))
                    return false;
        }

        prevEnd = startSample + numSamples;
        runningTotal += numSamples;
        maxGen = std::max(maxGen, region.generation);
        parsed[startSample] = std::move(region);
    }

    {
        std::lock_guard<std::mutex> lock(regionsMutex);
        regions = std::move(parsed);
        nextRegionGeneration = std::max(nextRegionGeneration, maxGen);
        contentRevision.fetch_add(1, std::memory_order_release);
    }
    return true;
}

} // namespace pitchnet::capture
