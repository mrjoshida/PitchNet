#include "../Source/Audio/Capture/MultiRegionCaptureManager.h"
#include "../Source/Models/Project.h"
#include "TestAssert.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <thread>
#include <vector>

namespace
{

juce::AudioBuffer<float> makeConstantBlock(int channels, int samples, float value)
{
    juce::AudioBuffer<float> buf(channels, samples);
    for (int ch = 0; ch < channels; ++ch)
        for (int i = 0; i < samples; ++i)
            buf.setSample(ch, i, value);
    return buf;
}

juce::AudioBuffer<float> makeRampBlock(int channels, int samples, float startVal, float step)
{
    juce::AudioBuffer<float> buf(channels, samples);
    for (int ch = 0; ch < channels; ++ch)
        for (int i = 0; i < samples; ++i)
            buf.setSample(ch, i, startVal + static_cast<float>(i) * step);
    return buf;
}

void sparseNonContiguousCapturesAndJitterSnap()
{
    pitchnet::capture::MultiRegionCaptureManager mgr;
    constexpr double kSr = 8000.0;
    mgr.prepare(kSr, 1, 100, 60, 2.0);
    mgr.armCapture();

    // Negative pre-roll block is clipped to [0, 50).
    auto pre = makeRampBlock(1, 100, -50.0f, 1.0f);
    mgr.processCaptureBlock(pre, true, -50);
    // +1 sample jitter snaps cleanly onto contiguous offset 50.
    auto cont = makeConstantBlock(1, 100, 0.25f);
    mgr.processCaptureBlock(cont, true, 51);
    // Non-contiguous jump to 100s (100000 samples) allocates zero silence for the gap.
    auto later = makeConstantBlock(1, 200, -0.5f);
    mgr.processCaptureBlock(later, true, 100000);
    mgr.processCaptureBlock(later, false);
    CHECK(mgr.shouldFinalize());
    CHECK(mgr.finalizeCapture());
    mgr.drainCapturedChunks(nullptr);

    const auto snaps = mgr.getRegionSnapshots();
    CHECK(snaps.size() == 2);
    CHECK(snaps[0].startSample == 0 && snaps[0].endSample == 150);
    CHECK(snaps[1].startSample == 100000 && snaps[1].endSample == 100200);
    CHECK(mgr.getTotalCapturedSamples() == 350);
    CHECK(snaps[0].dirty && snaps[1].dirty);

    // Confirm dirty-region payload clipped negative pre-roll properly.
    const auto dirty = mgr.getDirtyRegions(0.0);
    CHECK(dirty.size() == 2);
    CHECK(std::abs(dirty[0].rawAudio.getSample(0, 0) - 0.0f) < 1e-5f);
    CHECK(std::abs(dirty[0].rawAudio.getSample(0, 49) - 49.0f) < 1e-5f);
    CHECK(std::abs(dirty[0].rawAudio.getSample(0, 50) - 0.25f) < 1e-5f);
    CHECK(std::abs(dirty[1].rawAudio.getSample(0, 199) - (-0.5f)) < 1e-5f);
}

void overlappingPunchInAndStaleGenerationRejection()
{
    pitchnet::capture::MultiRegionCaptureManager mgr;
    constexpr double kSr = 8000.0;
    mgr.prepare(kSr, 1, 100, 60, 2.0);

    // Existing clean region covering [4000, 10000) with distinct raw/processed audio.
    auto baseRaw = makeConstantBlock(1, 6000, 0.2f);
    auto baseProc = makeConstantBlock(1, 6000, 0.8f);
    CHECK(mgr.ingestRegionAudio(4000, baseRaw, kSr, true));
    const auto genBefore = mgr.getRegionSnapshots()[0].generation;
    CHECK(mgr.setRegionProcessedAudio(4000, baseProc, kSr));
    CHECK(mgr.markRegionClean(4000, genBefore));
    CHECK(!mgr.getRegionSnapshots()[0].dirty);

    // Punch in across [5000, 7000) overwriting only that interior span.
    auto punch = makeConstantBlock(1, 2000, -0.4f);
    CHECK(mgr.ingestRegionAudio(5000, punch, kSr, true));
    const auto afterPunch = mgr.getRegionSnapshots();
    CHECK(afterPunch.size() == 1);
    CHECK(afterPunch[0].startSample == 4000 && afterPunch[0].endSample == 10000);
    CHECK(afterPunch[0].dirty);
    CHECK(afterPunch[0].generation > genBefore);

    // Stale generation markRegionClean must be rejected.
    CHECK(!mgr.markRegionClean(4000, genBefore));
    CHECK(mgr.getRegionSnapshots()[0].dirty);

    // Verify untouched prefix/suffix survived and punch-in overwrote [5000, 7000).
    const auto dirty = mgr.getDirtyRegions(0.0);
    CHECK(dirty.size() == 1);
    CHECK(std::abs(dirty[0].rawAudio.getSample(0, 500) - 0.2f) < 1e-5f);
    CHECK(std::abs(dirty[0].rawAudio.getSample(0, 1500) - (-0.4f)) < 1e-5f);
    CHECK(std::abs(dirty[0].rawAudio.getSample(0, 4500) - 0.2f) < 1e-5f);

    // Processed audio outside punch-in remains intact during playback.
    mgr.publishPlaybackSnapshot(kSr);
    juce::AudioBuffer<float> dry = makeConstantBlock(1, 64, 0.0f);
    juce::AudioBuffer<float> out(1, 64);
    juce::AudioPlayHead::PositionInfo pos;
    pos.setIsPlaying(false);
    pos.setTimeInSamples(4500);
    CHECK(mgr.processPlaybackBlock(dry, out, &pos));
    CHECK(std::abs(out.getSample(0, 32) - 0.8f) < 1e-4f);
    pos.setTimeInSamples(6000);
    CHECK(mgr.processPlaybackBlock(dry, out, &pos));
    CHECK(std::abs(out.getSample(0, 32) - (-0.4f)) < 1e-4f);

    // Current generation cleans the region cleanly.
    CHECK(mgr.markRegionClean(4000, afterPunch[0].generation));
    CHECK(!mgr.getRegionSnapshots()[0].dirty);
}

void targetedRangeCaptureClipsAndAutoFinalizes()
{
    pitchnet::capture::MultiRegionCaptureManager mgr;
    constexpr double kSr = 8000.0;
    mgr.prepare(kSr, 1, 100, 60, 2.0);
    CHECK(!mgr.armCaptureRange(100, 100));
    CHECK(!mgr.armCaptureRange(-1, 100));
    CHECK(mgr.armCaptureRange(500, 750));

    auto block = makeRampBlock(1, 100, 0.0f, 1.0f);
    mgr.processCaptureBlock(block, true, 300); // outside
    CHECK(mgr.getState() == pitchnet::capture::CaptureState::WaitingForAudio);
    mgr.processCaptureBlock(block, true, 450); // partial entry [500, 550)
    CHECK(mgr.getState() == pitchnet::capture::CaptureState::Capturing);
    CHECK(!mgr.shouldFinalize());
    mgr.processCaptureBlock(block, true, 550); // full [550, 650)
    mgr.processCaptureBlock(block, true, 650); // full [650, 750) -> end reached
    CHECK(mgr.shouldFinalize());
    CHECK(mgr.finalizeCapture());
    mgr.drainCapturedChunks(nullptr);

    const auto snaps = mgr.getRegionSnapshots();
    CHECK(snaps.size() == 1);
    CHECK(snaps[0].startSample == 500 && snaps[0].endSample == 750);
    const auto dirty = mgr.getDirtyRegions(0.0);
    CHECK(dirty.size() == 1);
    CHECK(std::abs(dirty[0].rawAudio.getSample(0, 0) - 50.0f) < 1e-4f);
    CHECK(std::abs(dirty[0].rawAudio.getSample(0, 249) - 99.0f) < 1e-4f);
}

void sparsePlaybackGapPassthroughAndResampling()
{
    pitchnet::capture::MultiRegionCaptureManager mgr;
    mgr.prepare(48000.0, 1, 128, 60, 2.0);
    auto r1 = makeConstantBlock(1, 4800, 0.35f);
    auto r2 = makeConstantBlock(1, 4800, -0.6f);
    CHECK(mgr.ingestRegionAudio(4800, r1, 48000.0, false));
    CHECK(mgr.ingestRegionAudio(24000, r2, 48000.0, false));
    mgr.publishPlaybackSnapshot(48000.0);

    juce::AudioBuffer<float> dry = makeConstantBlock(1, 128, 0.11f);
    juce::AudioBuffer<float> out(1, 128);
    juce::AudioPlayHead::PositionInfo pos;
    pos.setIsPlaying(false);

    // Gap returns false (caller keeps dry passthrough).
    pos.setTimeInSamples(12000);
    CHECK(!mgr.processPlaybackBlock(dry, out, &pos));

    // Interior of Region 1 is bit-exact (no edge fade distortion).
    pos.setTimeInSamples(6000);
    CHECK(mgr.processPlaybackBlock(dry, out, &pos));
    for (int i = 0; i < 128; ++i)
        CHECK(std::abs(out.getSample(0, i) - 0.35f) < 1e-6f);

    // Straddling entry into Region 1 keeps dry before 4800 and fades smoothly into 0.35f.
    pos.setTimeInSamples(4768);
    CHECK(mgr.processPlaybackBlock(dry, out, &pos));
    CHECK(std::abs(out.getSample(0, 0) - 0.11f) < 1e-6f);
    CHECK(std::abs(out.getSample(0, 31) - 0.11f) < 1e-6f);
    CHECK(out.getSample(0, 32) > 0.11f && out.getSample(0, 32) < 0.35f);
    CHECK(std::abs(out.getSample(0, 64) - 0.35f) < 1e-6f);

    // Sample-rate change 48k -> 44.1k resamples and re-indexes both regions cleanly.
    mgr.prepare(44100.0, 1, 128, 60, 2.0);
    const auto snaps44 = mgr.getRegionSnapshots();
    CHECK(snaps44.size() == 2);
    CHECK(std::abs(snaps44[0].startSeconds - 0.1) < 0.002);
    CHECK(std::abs(snaps44[1].startSeconds - 0.5) < 0.002);
    pos.setTimeInSamples(static_cast<std::int64_t>(std::llround(0.55 * 44100.0)));
    CHECK(mgr.processPlaybackBlock(dry, out, &pos));
    CHECK(std::abs(out.getSample(0, 64) - (-0.6f)) < 0.02f);
}

void lockFreeSpscStressTest()
{
    pitchnet::capture::MultiRegionCaptureManager mgr;
    constexpr double kSr = 48000.0;
    mgr.prepare(kSr, 2, 128, 120, 4.0);
    mgr.armCapture();

    std::atomic<bool> producerDone{false};
    constexpr int kBlocks = 400;
    constexpr int kBlockSize = 64;
    std::thread producer([&]() {
        auto blk = makeConstantBlock(2, kBlockSize, 0.25f);
        for (int i = 0; i < kBlocks; ++i)
        {
            const std::int64_t pos = (i < 200) ? i * kBlockSize : 48000 + (i - 200) * kBlockSize;
            mgr.processCaptureBlock(blk, true, pos);
            if ((i % 25) == 0)
                std::this_thread::yield();
        }
        mgr.processCaptureBlock(blk, false);
        mgr.finalizeCapture();
        producerDone.store(true, std::memory_order_release);
    });

    juce::AudioBuffer<float> dry = makeConstantBlock(2, kBlockSize, 0.0f);
    juce::AudioBuffer<float> out(2, kBlockSize);
    juce::AudioPlayHead::PositionInfo posInfo;
    posInfo.setIsPlaying(true);
    posInfo.setTimeInSamples(0);

    while (!producerDone.load(std::memory_order_acquire))
    {
        if (mgr.drainCapturedChunks(nullptr) > 0)
            mgr.publishPlaybackSnapshot(kSr);
        mgr.processPlaybackBlock(dry, out, &posInfo);
        std::this_thread::yield();
    }
    producer.join();
    mgr.drainCapturedChunks(nullptr);
    mgr.publishPlaybackSnapshot(kSr);

    CHECK(mgr.getDroppedBlockCount() == 0);
    const auto snaps = mgr.getRegionSnapshots();
    CHECK(snaps.size() == 2);
    CHECK(snaps[0].startSample == 0 && snaps[0].endSample == 200 * kBlockSize);
    CHECK(snaps[1].startSample == 48000 && snaps[1].endSample == 48000 + 200 * kBlockSize);
}

void binarySerializationRoundTripAndCorruptRejection()
{
    pitchnet::capture::MultiRegionCaptureManager src;
    src.prepare(48000.0, 2, 128, 60, 2.0);
    auto r1 = makeConstantBlock(2, 1000, 0.3f);
    auto p1 = makeConstantBlock(2, 1000, -0.3f);
    auto r2 = makeConstantBlock(1, 500, 0.7f);
    CHECK(src.ingestRegionAudio(2400, r1, 48000.0, false));
    CHECK(src.setRegionProcessedAudio(2400, p1, 48000.0));
    CHECK(src.ingestRegionAudio(96000, r2, 48000.0, true));

    juce::MemoryBlock blob;
    {
        juce::MemoryOutputStream out(blob, false);
        CHECK(src.serializeRegions(out));
    }

    pitchnet::capture::MultiRegionCaptureManager dst;
    dst.prepare(48000.0, 2, 128, 60, 2.0);
    {
        juce::MemoryInputStream in(blob, false);
        CHECK(dst.deserializeRegions(in));
    }

    const auto snaps = dst.getRegionSnapshots();
    CHECK(snaps.size() == 2);
    CHECK(snaps[0].startSample == 2400 && snaps[0].endSample == 3400);
    CHECK(!snaps[0].dirty && snaps[0].hasProcessed);
    CHECK(snaps[1].startSample == 96000 && snaps[1].endSample == 96500);
    CHECK(snaps[1].dirty && !snaps[1].hasProcessed);

    // Truncated stream fails without mutating existing valid regions.
    {
        juce::MemoryBlock truncated(blob.getData(), blob.getSize() / 2);
        juce::MemoryInputStream in(truncated, false);
        CHECK(!dst.deserializeRegions(in));
        CHECK(dst.getRegionCount() == 2);
    }

    // Bad magic fails without mutating state.
    {
        juce::MemoryBlock badMagic(blob);
        static_cast<unsigned char*>(badMagic.getData())[0] ^= 0xFF;
        juce::MemoryInputStream in(badMagic, false);
        CHECK(!dst.deserializeRegions(in));
        CHECK(dst.getRegionCount() == 2);
    }
}

void deserializeBeforePrepareAndMixedRateRejection()
{
    pitchnet::capture::MultiRegionCaptureManager src48;
    src48.prepare(48000.0, 1, 128, 10, 1.0);
    auto audio48 = makeConstantBlock(1, 48000 * 10, 0.25f);
    CHECK(src48.ingestRegionAudio(0, audio48, 48000.0, false));
    juce::MemoryBlock blob;
    {
        juce::MemoryOutputStream out(blob, false);
        CHECK(src48.serializeRegions(out));
    }

    // Unprepared manager (default 44.1kHz budget) must still accept 10s @ 48kHz
    // and then resample cleanly when prepare(44100.0) runs later.
    pitchnet::capture::MultiRegionCaptureManager dst;
    dst.setMaxCaptureSeconds(10);
    {
        juce::MemoryInputStream in(blob, false);
        CHECK(dst.deserializeRegions(in));
    }
    CHECK(std::abs(dst.getSampleRate() - 48000.0) < 1.0);
    CHECK(dst.getRegionCount() == 1);
    dst.prepare(44100.0, 1, 128, 10, 1.0);
    const auto snaps = dst.getRegionSnapshots();
    CHECK(snaps.size() == 1);
    CHECK(std::abs(snaps[0].sampleRate - 44100.0) < 1.0);
    CHECK(std::abs((snaps[0].endSeconds - snaps[0].startSeconds) - 10.0) < 0.05);

    // Mixed sample rates inside one serialized stream must be rejected cleanly.
    juce::MemoryBlock mixed;
    {
        juce::MemoryOutputStream out(mixed, false);
        out.writeInt(static_cast<int>(pitchnet::capture::MultiRegionCaptureManager::kMultiRegionCaptureMagic));
        out.writeInt(pitchnet::capture::MultiRegionCaptureManager::kMultiRegionCaptureVersion);
        out.writeInt(2);
        auto writeOne = [&](std::int64_t start, double sr) {
            out.writeInt64(start);
            out.writeDouble(sr);
            out.writeInt(1);
            out.writeInt(16);
            out.writeBool(false);
            out.writeInt64(1);
            out.writeBool(false);
            out.writeInt(0);
            for (int i = 0; i < 16; ++i)
                out.writeFloat(0.1f);
        };
        writeOne(0, 48000.0);
        writeOne(100, 44100.0);
    }
    {
        juce::MemoryInputStream in(mixed, false);
        CHECK(!dst.deserializeRegions(in));
        CHECK(dst.getRegionCount() == 1);
    }
}

void resamplingCloseRegionsPreservesMonotonicity()
{
    pitchnet::capture::MultiRegionCaptureManager mgr;
    mgr.prepare(96000.0, 1, 64, 60, 1.0);
    // 1-sample gap at 96kHz would round into collision at 44.1kHz without monotonic spans.
    auto r1 = makeConstantBlock(1, 12, 0.3f);
    auto r2 = makeConstantBlock(1, 15, -0.4f);
    CHECK(mgr.ingestRegionAudio(12, r1, 96000.0, false));
    CHECK(mgr.ingestRegionAudio(25, r2, 96000.0, false));

    mgr.publishPlaybackSnapshot(44100.0);
    mgr.prepare(44100.0, 1, 64, 60, 1.0);
    const auto snaps = mgr.getRegionSnapshots();
    CHECK(snaps.size() == 2);
    CHECK(snaps[1].startSample >= snaps[0].endSample);

    juce::MemoryBlock blob;
    {
        juce::MemoryOutputStream out(blob, false);
        CHECK(mgr.serializeRegions(out));
    }
    pitchnet::capture::MultiRegionCaptureManager reloaded;
    reloaded.prepare(44100.0, 1, 64, 60, 1.0);
    {
        juce::MemoryInputStream in(blob, false);
        CHECK(reloaded.deserializeRegions(in));
    }
    CHECK(reloaded.getRegionCount() == 2);
}

void stateMachineStopRearmAndStaleFinalizeSafety()
{
    pitchnet::capture::MultiRegionCaptureManager mgr;
    mgr.prepare(8000.0, 1, 64, 60, 1.0);
    mgr.armCapture();
    auto blk = makeConstantBlock(1, 64, 0.5f);
    mgr.processCaptureBlock(blk, true, 0);
    CHECK(mgr.getState() == pitchnet::capture::CaptureState::Capturing);
    mgr.processCaptureBlock(blk, false);
    CHECK(mgr.shouldFinalize());

    // Stop clears finalize request and discards pre-stop chunks.
    mgr.stopCapture();
    CHECK(!mgr.shouldFinalize());
    CHECK(mgr.getState() == pitchnet::capture::CaptureState::Idle);
    CHECK(mgr.getRegionCount() == 0);

    // Re-arm must NOT immediately finalize on the first playing block.
    mgr.armCapture();
    CHECK(!mgr.shouldFinalize());
    mgr.processCaptureBlock(blk, true, 8000);
    CHECK(mgr.getState() == pitchnet::capture::CaptureState::Capturing);
    CHECK(!mgr.shouldFinalize());
    mgr.processCaptureBlock(blk, false);
    CHECK(mgr.shouldFinalize());
    CHECK(mgr.finalizeCapture());
    CHECK(!mgr.shouldFinalize());
    mgr.drainCapturedChunks(nullptr);
    CHECK(mgr.getRegionCount() == 1);
    CHECK(mgr.getRegionSnapshots()[0].startSample == 8000);
}

void syncProcessedAudioSkipsDirtyAndPartialRegions()
{
    pitchnet::capture::MultiRegionCaptureManager mgr;
    mgr.prepare(8000.0, 1, 64, 60, 1.0);
    auto r1 = makeConstantBlock(1, 800, 0.2f);
    auto r2 = makeConstantBlock(1, 800, 0.3f);
    auto r3 = makeConstantBlock(1, 800, 0.4f);
    CHECK(mgr.ingestRegionAudio(0, r1, 8000.0, false));
    CHECK(mgr.ingestRegionAudio(1000, r2, 8000.0, true));
    CHECK(mgr.ingestRegionAudio(2000, r3, 8000.0, false));

    Project proj;
    auto& ad = proj.getAudioData();
    ad.sampleRate = 8000;
    ad.waveform = makeConstantBlock(1, 2400, 0.9f); // covers r1 completely, r3 only partially
    mgr.syncProcessedAudioFromProject(proj);

    const auto snaps = mgr.getRegionSnapshots();
    CHECK(snaps.size() == 3);
    CHECK(snaps[0].hasProcessed);
    CHECK(!snaps[1].hasProcessed); // skipped because dirty
    CHECK(!snaps[2].hasProcessed); // skipped because pEnd (2800) > projSamples (2400)
}

void monoToStereoContiguousAppendDuplicatesChannel0()
{
    pitchnet::capture::MultiRegionCaptureManager mgr;
    mgr.prepare(8000.0, 2, 64, 60, 1.0);
    auto mono = makeConstantBlock(1, 100, 0.6f);
    auto stereo = makeConstantBlock(2, 100, -0.2f);
    CHECK(mgr.ingestRegionAudio(0, mono, 8000.0, true));
    CHECK(mgr.ingestRegionAudio(100, stereo, 8000.0, true));

    const auto dirty = mgr.getDirtyRegions(0.0);
    CHECK(dirty.size() == 1);
    CHECK(dirty[0].rawAudio.getNumChannels() == 2);
    CHECK(std::abs(dirty[0].rawAudio.getSample(0, 50) - 0.6f) < 1e-5f);
    CHECK(std::abs(dirty[0].rawAudio.getSample(1, 50) - 0.6f) < 1e-5f);
    CHECK(std::abs(dirty[0].rawAudio.getSample(0, 150) - (-0.2f)) < 1e-5f);
    CHECK(std::abs(dirty[0].rawAudio.getSample(1, 150) - (-0.2f)) < 1e-5f);
}

void fifoWrapAroundAndOverflowDropAccounting()
{
    pitchnet::capture::MultiRegionCaptureManager mgr;
    // Small ring (0.25s @ 8kHz = 2000 samples, clamped min 32768 samples).
    mgr.prepare(8000.0, 1, 64, 60, 0.25);
    mgr.armCapture();
    auto blk = makeConstantBlock(1, 1024, 0.1f);
    // Write 40 blocks = 40960 samples (> 32768) without draining: must drop excess safely.
    for (int i = 0; i < 40; ++i)
        mgr.processCaptureBlock(blk, true, i * 1024);
    CHECK(mgr.getDroppedBlockCount() > 0);
    mgr.drainCapturedChunks(nullptr);
    const auto dropsAfterDrain = mgr.getDroppedBlockCount();
    // Subsequent blocks after drain succeed and wrap around cleanly.
    for (int i = 40; i < 50; ++i)
        mgr.processCaptureBlock(blk, true, i * 1024);
    CHECK(mgr.getDroppedBlockCount() == dropsAfterDrain);
    mgr.processCaptureBlock(blk, false);
    CHECK(mgr.finalizeCapture());
    mgr.drainCapturedChunks(nullptr);
    CHECK(mgr.getTotalCapturedSamples() > 32768);
}

void prepareRateChangeSlicesOverallocatedProcessedAudio()
{
    pitchnet::capture::MultiRegionCaptureManager mgr;
    mgr.prepare(48000.0, 1, 128, 60, 1.0);
    auto r1 = makeConstantBlock(1, 1200, 0.25f);
    auto r2 = makeConstantBlock(1, 300, 0.25f);
    CHECK(mgr.ingestRegionAudio(0, r1, 48000.0, false));
    CHECK(mgr.setRegionProcessedAudio(0, makeConstantBlock(1, 1200, 0.75f), 48000.0));
    // Contiguous append grows processedAudio capacity in powers of 2 (> validSamples).
    CHECK(mgr.ingestRegionAudio(1200, r2, 48000.0, false));
    mgr.prepare(44100.0, 1, 128, 60, 1.0);
    const auto snaps = mgr.getRegionSnapshots();
    CHECK(snaps.size() == 1 && snaps[0].hasProcessed);
    // Tail sample near end of region must remain non-zero (not dragged down by trailing zeros).
    juce::AudioBuffer<float> dry = makeConstantBlock(1, 64, 0.0f);
    juce::AudioBuffer<float> out(1, 64);
    juce::AudioPlayHead::PositionInfo pos;
    pos.setIsPlaying(false);
    pos.setTimeInSamples(snaps[0].endSample - 128);
    CHECK(mgr.processPlaybackBlock(dry, out, &pos));
    CHECK(std::abs(out.getSample(0, 32) - 0.25f) < 0.05f);
}

void deserializeMaxBudgetRateConversionAndSnapshotInvalidation()
{
    pitchnet::capture::MultiRegionCaptureManager src;
    src.prepare(96000.0, 1, 64, 1, 1.0);
    // Fill exact 1s budget across two close regions.
    auto r1 = makeConstantBlock(1, 48000, 0.3f);
    auto r2 = makeConstantBlock(1, 48000, -0.3f);
    CHECK(src.ingestRegionAudio(0, r1, 96000.0, false));
    CHECK(src.ingestRegionAudio(48001, r2, 96000.0, false));
    juce::MemoryBlock blob;
    {
        juce::MemoryOutputStream out(blob, false);
        CHECK(src.serializeRegions(out));
    }

    pitchnet::capture::MultiRegionCaptureManager dst;
    dst.prepare(44100.0, 1, 64, 1, 1.0);
    CHECK(dst.ingestRegionAudio(0, makeConstantBlock(1, 1000, 0.9f), 44100.0, false));
    dst.publishPlaybackSnapshot(44100.0);
    CHECK(dst.hasPlaybackSnapshot());
    {
        juce::MemoryInputStream in(blob, false);
        CHECK(dst.deserializeRegions(in));
    }
    CHECK(dst.getRegionCount() == 2);
    CHECK(!dst.hasPlaybackSnapshot()); // stale snapshot invalidated on direct deserialize
}

void finalizeGenerationGuardAndNoPostFinalizeLeak()
{
    pitchnet::capture::MultiRegionCaptureManager mgr;
    mgr.prepare(8000.0, 1, 64, 60, 1.0);
    CHECK(mgr.armCaptureRange(0, 128));
    auto blk = makeConstantBlock(1, 64, 0.5f);
    mgr.processCaptureBlock(blk, true, 0);
    mgr.processCaptureBlock(blk, true, 64);
    const auto finGen = mgr.getFinalizeRequestGeneration();
    CHECK(finGen != 0);
    // Wrong expected generation must fail.
    CHECK(!mgr.finalizeCapture(nullptr, finGen + 1));
    bool targeted = false;
    CHECK(mgr.finalizeCapture(&targeted, finGen));
    CHECK(targeted);
    // Post-finalize drain completes and advances generation to Idle so subsequent blocks drop.
    mgr.drainCapturedChunks(nullptr);
    CHECK(mgr.getState() == pitchnet::capture::CaptureState::Idle);
    mgr.processCaptureBlock(blk, true, 128);
    mgr.drainCapturedChunks(nullptr);
    CHECK(mgr.getTotalCapturedSamples() == 128);

    // Re-arming after an abandoned unfinalized arm discards the abandoned chunks.
    mgr.armCapture();
    mgr.processCaptureBlock(blk, true, 2000);
    CHECK(mgr.armCaptureRange(4000, 4064));
    mgr.processCaptureBlock(blk, true, 4000);
    bool t2 = false;
    CHECK(mgr.finalizeCapture(&t2));
    CHECK(t2);
    mgr.drainCapturedChunks(nullptr);
    const auto snaps = mgr.getRegionSnapshots();
    CHECK(snaps.size() == 2);
    CHECK(snaps[0].startSample == 0 && snaps[1].startSample == 4000);
}

void aliasedPlaybackAndOverMaxChannelsRejected()
{
    pitchnet::capture::MultiRegionCaptureManager mgr;
    mgr.prepare(8000.0, 2, 64, 60, 1.0);
    CHECK(!mgr.ingestRegionAudio(0, makeConstantBlock(33, 64, 0.2f), 8000.0, false));
    CHECK(mgr.ingestRegionAudio(0, makeConstantBlock(2, 128, 0.4f), 8000.0, false));
    mgr.publishPlaybackSnapshot(8000.0);

    // Aliased &input == &output must not trigger overlapping memcpy and must still output region audio.
    juce::AudioBuffer<float> buf = makeConstantBlock(2, 64, 0.1f);
    juce::AudioPlayHead::PositionInfo pos;
    pos.setIsPlaying(false);
    pos.setTimeInSamples(32);
    CHECK(mgr.processPlaybackBlock(buf, buf, &pos));
    CHECK(std::abs(buf.getSample(0, 32) - 0.4f) < 1e-5f);
}

void syncProcessedAudioToleratesOneSampleRoundingMismatch()
{
    pitchnet::capture::MultiRegionCaptureManager mgr;
    mgr.prepare(48000.0, 1, 64, 60, 1.0);
    // 48kHz -> 44.1kHz counterexample: pEnd = llround(88212.8625) = 88213 vs projSamples = 88212.
    CHECK(mgr.ingestRegionAudio(48007, makeConstantBlock(1, 48007, 0.2f), 48000.0, false));
    Project proj;
    auto& ad = proj.getAudioData();
    ad.sampleRate = 44100;
    ad.waveform = makeConstantBlock(1, 88212, 0.8f);
    mgr.syncProcessedAudioFromProject(proj);
    CHECK(mgr.getRegionSnapshots()[0].hasProcessed);
}

void maxTotalCapturedSamplesBudgetRejection()
{
    pitchnet::capture::MultiRegionCaptureManager mgr;
    mgr.prepare(8000.0, 1, 64, 1, 1.0); // 8000 sample max budget
    CHECK(mgr.ingestRegionAudio(0, makeConstantBlock(1, 8000, 0.2f), 8000.0, false));
    // Disjoint addition exceeds budget.
    CHECK(!mgr.ingestRegionAudio(10000, makeConstantBlock(1, 1, 0.3f), 8000.0, false));
    // In-place punch-in overwrite adds 0 net samples and succeeds.
    CHECK(mgr.ingestRegionAudio(1000, makeConstantBlock(1, 500, -0.3f), 8000.0, true));
    CHECK(mgr.getTotalCapturedSamples() == 8000);
}

void currentAndDirtyChecksAndExtremeSampleGuards()
{
    pitchnet::capture::MultiRegionCaptureManager mgr;
    mgr.prepare(48000.0, 2, 64, 60, 1.0);
    CHECK(mgr.ingestRegionAudio(1000, makeConstantBlock(2, 500, 0.25f), 48000.0, true));
    const auto gen1 = mgr.getRegionSnapshots()[0].generation;
    CHECK(mgr.isRegionCurrentAndDirty(1000, gen1));
    CHECK(!mgr.isRegionCurrentAndDirty(1000, gen1 + 1));

    // >32 channels rejected by setRegionProcessedAudio.
    CHECK(!mgr.setRegionProcessedAudio(1000, makeConstantBlock(33, 500, 0.5f), 48000.0));

    // Overlapping punch-in shifting key to 500 supersedes old (1000, gen1) entry.
    CHECK(mgr.ingestRegionAudio(500, makeConstantBlock(2, 800, -0.25f), 48000.0, true));
    CHECK(!mgr.isRegionCurrentAndDirty(1000, gen1));
    const auto gen2 = mgr.getRegionSnapshots()[0].generation;
    CHECK(mgr.isRegionCurrentAndDirty(500, gen2));
    CHECK(mgr.markRegionClean(500, gen2));
    CHECK(!mgr.isRegionCurrentAndDirty(500, gen2));

    // Pathological INT64_MAX -> negative jump must not trigger signed overflow UB.
    mgr.armCapture();
    auto blk = makeConstantBlock(2, 64, 0.1f);
    mgr.processCaptureBlock(blk, true, std::numeric_limits<std::int64_t>::max() - 10);
    mgr.processCaptureBlock(blk, true, -100);
    mgr.publishPlaybackSnapshot(48000.0);
    juce::AudioBuffer<float> out(2, 64);
    juce::AudioPlayHead::PositionInfo pos;
    pos.setIsPlaying(true);
    pos.setTimeInSamples(std::numeric_limits<std::int64_t>::max() - 10);
    CHECK(!mgr.processPlaybackBlock(blk, out, &pos));
    pos.setTimeInSamples(-100);
    CHECK(!mgr.processPlaybackBlock(blk, out, &pos));

    // Single non-oversized block crossing negative pre-roll into sample 0 renders dry then wet (M5).
    CHECK(mgr.prepare(48000.0, 2, 512, 60, 1.0));
    CHECK(mgr.ingestRegionAudio(0, makeConstantBlock(2, 1024, 0.7f), 48000.0, false));
    mgr.publishPlaybackSnapshot(48000.0);
    juce::AudioBuffer<float> dryPre = makeConstantBlock(2, 512, 0.1f);
    juce::AudioBuffer<float> outPre(2, 512);
    juce::AudioPlayHead::PositionInfo prePos;
    prePos.setIsPlaying(true);
    prePos.setTimeInSamples(-256);
    CHECK(mgr.processPlaybackBlock(dryPre, outPre, &prePos));
    CHECK(std::abs(outPre.getSample(0, 100) - 0.1f) < 1e-5f);
    CHECK(std::abs(outPre.getSample(0, 400) - 0.7f) < 1e-4f);

    // Invalid prepare() returns false without clearing existing regions or snapshot.
    mgr.clearAllRegions();
    CHECK(mgr.prepare(48000.0, 2, 64, 60, 1.0));
    CHECK(mgr.ingestRegionAudio(0, makeConstantBlock(2, 128, 0.3f), 48000.0, false));
    mgr.publishPlaybackSnapshot(48000.0);
    CHECK(mgr.hasPlaybackSnapshot());
    CHECK(!mgr.prepare(0.0, 2, 64, 60, 1.0));
    CHECK(!mgr.prepare(std::numeric_limits<double>::quiet_NaN(), 2, 64, 60, 1.0));
    CHECK(mgr.getRegionCount() == 1);
    CHECK(mgr.hasPlaybackSnapshot());

    // snapshotEpoch prevents concurrent publishPlaybackSnapshot() from resurrecting cleared audio.
    std::atomic<bool> stopStress{false};
    std::thread publisher([&]() {
        while (!stopStress.load(std::memory_order_acquire))
            mgr.publishPlaybackSnapshot(48000.0);
    });
    for (int i = 0; i < 50; ++i)
    {
        mgr.ingestRegionAudio(0, makeConstantBlock(2, 128, 0.3f), 48000.0, false);
        mgr.clearAllRegions();
        CHECK(mgr.getRegionCount() == 0);
    }
    stopStress.store(true, std::memory_order_release);
    publisher.join();
    mgr.clearAllRegions();
    CHECK(mgr.getRegionCount() == 0);
    CHECK(!mgr.hasPlaybackSnapshot());
}

void round7BudgetSlackShortDropGenBoundsAndDeserializeDisarm()
{
    // M1: 96kHz exact 1s budget across 3 regions -> prepare(44100.0) -> serialize -> deserialize at 44.1kHz succeeds.
    {
        pitchnet::capture::MultiRegionCaptureManager mgr;
        mgr.prepare(96000.0, 1, 64, 1, 1.0);
        CHECK(mgr.ingestRegionAudio(0, makeConstantBlock(1, 1, 0.2f), 96000.0, false));
        CHECK(mgr.ingestRegionAudio(100, makeConstantBlock(1, 1, 0.3f), 96000.0, false));
        CHECK(mgr.ingestRegionAudio(200, makeConstantBlock(1, 95998, 0.4f), 96000.0, false));
        CHECK(mgr.getTotalCapturedSamples() == 96000);
        CHECK(mgr.prepare(44100.0, 1, 64, 1, 1.0));
        juce::MemoryBlock blob;
        {
            juce::MemoryOutputStream out(blob, false);
            CHECK(mgr.serializeRegions(out));
        }
        pitchnet::capture::MultiRegionCaptureManager reloaded;
        reloaded.prepare(44100.0, 1, 64, 1, 1.0);
        {
            juce::MemoryInputStream in(blob, false);
            CHECK(reloaded.deserializeRegions(in));
        }
        CHECK(reloaded.getRegionCount() == 3);
    }

    // M2: Short (<0.5s) targeted region and restored region survive getDirtyRegions(0.5);
    // short untargeted region is dropped.
    {
        pitchnet::capture::MultiRegionCaptureManager mgr;
        mgr.prepare(8000.0, 1, 64, 60, 1.0);
        auto blk = makeConstantBlock(1, 1000, 0.25f); // 0.125s < 0.5s
        CHECK(mgr.armCaptureRange(0, 1000));
        mgr.processCaptureBlock(blk, true, 0);
        bool targeted = false;
        CHECK(mgr.finalizeCapture(&targeted));
        CHECK(targeted);
        mgr.drainCapturedChunks(nullptr);

        mgr.armCapture();
        mgr.processCaptureBlock(blk, true, 8000);
        mgr.processCaptureBlock(blk, false);
        CHECK(mgr.finalizeCapture(&targeted));
        CHECK(!targeted);
        mgr.drainCapturedChunks(nullptr);
        CHECK(mgr.getRegionCount() == 2);

        const auto dirty = mgr.getDirtyRegions(0.5);
        CHECK(dirty.size() == 1);
        CHECK(dirty[0].startSample == 0);
        CHECK(mgr.getRegionCount() == 1);

        // Restored short dirty region must also survive getDirtyRegions(0.5).
        juce::MemoryBlock blob;
        {
            juce::MemoryOutputStream out(blob, false);
            CHECK(mgr.serializeRegions(out));
        }
        pitchnet::capture::MultiRegionCaptureManager restored;
        restored.prepare(8000.0, 1, 64, 60, 1.0);
        {
            juce::MemoryInputStream in(blob, false);
            CHECK(restored.deserializeRegions(in));
        }
        CHECK(restored.getDirtyRegions(0.5).size() == 1);
    }

    // M3: Serialized blob with generation == INT64_MAX must be rejected cleanly.
    {
        pitchnet::capture::MultiRegionCaptureManager mgr;
        mgr.prepare(8000.0, 1, 64, 60, 1.0);
        juce::MemoryBlock badGen;
        {
            juce::MemoryOutputStream out(badGen, false);
            out.writeInt(static_cast<int>(pitchnet::capture::MultiRegionCaptureManager::kMultiRegionCaptureMagic));
            out.writeInt(pitchnet::capture::MultiRegionCaptureManager::kMultiRegionCaptureVersion);
            out.writeInt(1);
            out.writeInt64(0);
            out.writeDouble(8000.0);
            out.writeInt(1);
            out.writeInt(16);
            out.writeBool(true);
            out.writeInt64(std::numeric_limits<juce::int64>::max());
            out.writeBool(false);
            out.writeInt(0);
            for (int i = 0; i < 16; ++i)
                out.writeFloat(0.1f);
        }
        juce::MemoryInputStream in(badGen, false);
        CHECK(!mgr.deserializeRegions(in));
        CHECK(mgr.getRegionCount() == 0);
    }

    // M5: Budget/timeline rejections increment getDroppedBlockCount().
    {
        pitchnet::capture::MultiRegionCaptureManager mgr;
        mgr.prepare(8000.0, 1, 64, 1, 1.0);
        const auto dropsBefore = mgr.getDroppedBlockCount();
        CHECK(mgr.ingestRegionAudio(0, makeConstantBlock(1, 8000, 0.2f), 8000.0, false));
        CHECK(!mgr.ingestRegionAudio(16000, makeConstantBlock(1, 64, 0.2f), 8000.0, false));
        CHECK(mgr.getDroppedBlockCount() == dropsBefore + 1);
        const std::int64_t beyond24h = static_cast<std::int64_t>(8000) * 3600 * 24 + 100;
        CHECK(!mgr.ingestRegionAudio(beyond24h, makeConstantBlock(1, 64, 0.2f), 8000.0, false));
        CHECK(mgr.getDroppedBlockCount() == dropsBefore + 2);
    }

    // L5: Direct deserializeRegions() while armed disarms capture and discards stale FIFO chunks.
    {
        pitchnet::capture::MultiRegionCaptureManager src;
        src.prepare(8000.0, 1, 64, 60, 1.0);
        CHECK(src.ingestRegionAudio(0, makeConstantBlock(1, 128, 0.5f), 8000.0, false));
        juce::MemoryBlock blob;
        {
            juce::MemoryOutputStream out(blob, false);
            CHECK(src.serializeRegions(out));
        }

        pitchnet::capture::MultiRegionCaptureManager dst;
        dst.prepare(8000.0, 1, 64, 60, 1.0);
        dst.armCapture();
        dst.processCaptureBlock(makeConstantBlock(1, 256, 0.9f), true, 4000);
        CHECK(dst.getState() == pitchnet::capture::CaptureState::Capturing);
        {
            juce::MemoryInputStream in(blob, false);
            CHECK(dst.deserializeRegions(in));
        }
        CHECK(dst.getState() == pitchnet::capture::CaptureState::Idle);
        dst.drainCapturedChunks(nullptr);
        CHECK(dst.getRegionCount() == 1);
        CHECK(dst.getTotalCapturedSamples() == 128);
    }
}

void round8PrepareRaceGenZeroAndMaxRegionCap()
{
    // H1/M1: concurrent prepare() vs processCaptureBlock() / processPlaybackBlock() stress test.
    {
        pitchnet::capture::MultiRegionCaptureManager mgr;
        CHECK(mgr.prepare(48000.0, 2, 128, 60, 1.0));
        CHECK(mgr.ingestRegionAudio(0, makeConstantBlock(2, 256, 0.3f), 48000.0, false));
        mgr.publishPlaybackSnapshot(48000.0);
        mgr.armCapture();
        std::atomic<bool> stop{false};
        std::thread audio([&]() {
            auto in = makeConstantBlock(2, 64, 0.2f);
            juce::AudioBuffer<float> out(2, 64);
            juce::AudioPlayHead::PositionInfo pos;
            pos.setIsPlaying(true);
            std::int64_t sample = 0;
            while (!stop.load(std::memory_order_acquire))
            {
                pos.setTimeInSamples(sample);
                mgr.processCaptureBlock(in, true, sample);
                mgr.processPlaybackBlock(in, out, &pos);
                sample += 64;
            }
        });
        for (int i = 0; i < 30; ++i)
        {
            const double sr = (i % 2 == 0) ? 44100.0 : 48000.0;
            mgr.prepare(sr, 2, 128, 60, 1.0);
            mgr.armCapture();
        }
        stop.store(true, std::memory_order_release);
        audio.join();
    }

    // L3: deserializeRegions() rejects genRaw == 0.
    {
        pitchnet::capture::MultiRegionCaptureManager mgr;
        mgr.prepare(8000.0, 1, 64, 60, 1.0);
        juce::MemoryBlock badGen0;
        {
            juce::MemoryOutputStream out(badGen0, false);
            out.writeInt(static_cast<int>(pitchnet::capture::MultiRegionCaptureManager::kMultiRegionCaptureMagic));
            out.writeInt(pitchnet::capture::MultiRegionCaptureManager::kMultiRegionCaptureVersion);
            out.writeInt(1);
            out.writeInt64(0);
            out.writeDouble(8000.0);
            out.writeInt(1);
            out.writeInt(16);
            out.writeBool(false);
            out.writeInt64(0); // invalid sentinel generation
            out.writeBool(false);
            out.writeInt(0);
            for (int i = 0; i < 16; ++i)
                out.writeFloat(0.1f);
        }
        juce::MemoryInputStream in(badGen0, false);
        CHECK(!mgr.deserializeRegions(in));
        CHECK(mgr.getRegionCount() == 0);
    }

    // L1: disjoint insert past kMaxSerializedRegions (4096) returns false and increments droppedBlocks.
    {
        pitchnet::capture::MultiRegionCaptureManager mgr;
        mgr.prepare(8000.0, 1, 64, 60, 1.0);
        auto oneSample = makeConstantBlock(1, 1, 0.1f);
        for (int i = 0; i < 4096; ++i)
            CHECK(mgr.ingestRegionAudio(static_cast<std::int64_t>(i) * 10, oneSample, 8000.0, false));
        CHECK(mgr.getRegionCount() == 4096);
        const auto dropsBefore = mgr.getDroppedBlockCount();
        CHECK(!mgr.ingestRegionAudio(409600, oneSample, 8000.0, false));
        CHECK(mgr.getDroppedBlockCount() == dropsBefore + 1);
        CHECK(mgr.getRegionCount() == 4096);
    }

    // M5: prepare() lowering maxCaptureSeconds across a rate change enforces the new budget;
    // syncProcessedAudioFromProject() does not bump contentRevision when audio is unchanged.
    {
        pitchnet::capture::MultiRegionCaptureManager mgr;
        CHECK(mgr.prepare(48000.0, 1, 64, 10, 1.0));
        CHECK(mgr.ingestRegionAudio(0, makeConstantBlock(1, 48000, 0.2f), 48000.0, false));
        CHECK(mgr.ingestRegionAudio(96000, makeConstantBlock(1, 48000, 0.3f), 48000.0, false));
        CHECK(mgr.prepare(44100.0, 1, 64, 1, 1.0));
        juce::MemoryBlock blob;
        {
            juce::MemoryOutputStream out(blob, false);
            CHECK(mgr.serializeRegions(out));
        }
        pitchnet::capture::MultiRegionCaptureManager reloaded;
        reloaded.prepare(44100.0, 1, 64, 1, 1.0);
        {
            juce::MemoryInputStream in(blob, false);
            CHECK(reloaded.deserializeRegions(in));
        }
        CHECK(reloaded.getRegionCount() == 1);

        Project proj;
        auto& audio = proj.getAudioData();
        audio.sampleRate = 44100;
        audio.waveform = makeConstantBlock(1, 44100, 0.5f);
        reloaded.syncProcessedAudioFromProject(proj);
        const auto rev1 = reloaded.getContentRevision();
        reloaded.syncProcessedAudioFromProject(proj);
        CHECK(reloaded.getContentRevision() == rev1);
    }

    // M7: pre-resample budget rejection (8kHz -> 384kHz, 48x upsample).
    {
        pitchnet::capture::MultiRegionCaptureManager mgr;
        CHECK(mgr.prepare(384000.0, 1, 64, 1, 1.0)); // maxTotal = 384000
        const auto dropsBefore = mgr.getDroppedBlockCount();
        CHECK(!mgr.ingestRegionAudio(0, makeConstantBlock(1, 10000, 0.2f), 8000.0, false));
        CHECK(mgr.getDroppedBlockCount() == dropsBefore + 1);
        CHECK(mgr.getRegionCount() == 0);
    }

    // H2: drainCapturedChunks atomically reports finalized Complete -> Idle transition once.
    {
        pitchnet::capture::MultiRegionCaptureManager mgr;
        CHECK(mgr.prepare(8000.0, 1, 64, 60, 1.0));
        CHECK(mgr.armCaptureRange(0, 64));
        mgr.processCaptureBlock(makeConstantBlock(1, 64, 0.4f), true, 0);
        bool targeted = false;
        CHECK(mgr.finalizeCapture(&targeted));
        CHECK(targeted);
        bool drainedFinalized = false;
        bool drainedTargeted = false;
        mgr.drainCapturedChunks(nullptr, &drainedFinalized, &drainedTargeted);
        CHECK(drainedFinalized);
        CHECK(drainedTargeted);
        CHECK(mgr.getState() == pitchnet::capture::CaptureState::Idle);
        mgr.drainCapturedChunks(nullptr, &drainedFinalized, &drainedTargeted);
        CHECK(!drainedFinalized);
    }

    // H1 (Round 11): armCapture / armCaptureRange propagate Complete -> Idle handoff.
    {
        pitchnet::capture::MultiRegionCaptureManager mgr;
        CHECK(mgr.prepare(8000.0, 1, 64, 60, 1.0));
        CHECK(mgr.armCaptureRange(0, 64));
        mgr.processCaptureBlock(makeConstantBlock(1, 64, 0.3f), true, 0);
        bool targeted = false;
        CHECK(mgr.finalizeCapture(&targeted));
        CHECK(targeted);
        bool df = false, dt = false;
        mgr.armCapture(&df, &dt);
        CHECK(df && dt);

        mgr.processCaptureBlock(makeConstantBlock(1, 64, 0.3f), true, 128);
        mgr.processCaptureBlock(makeConstantBlock(1, 64, 0.3f), false);
        CHECK(mgr.finalizeCapture(&targeted));
        CHECK(!targeted);
        df = false;
        dt = true;
        CHECK(mgr.armCaptureRange(256, 320, &df, &dt));
        CHECK(df && !dt);
    }

    // M6 (Round 11): prepare() invokes onAudioIdle only when valid & quiesced.
    {
        pitchnet::capture::MultiRegionCaptureManager mgr;
        int calls = 0;
        CHECK(!mgr.prepare(0.0, 1, 64, 60, 1.0, [&]() { ++calls; }));
        CHECK(calls == 0);
        CHECK(mgr.prepare(8000.0, 1, 64, 60, 1.0, [&]() { ++calls; }));
        CHECK(calls == 1);
    }
}

void round12ArmFailureCleanupAndGrowthCap()
{
    // H2 (Round 12): failed armCaptureRange clears targetRangeActive / does not leave stale range.
    {
        pitchnet::capture::MultiRegionCaptureManager mgr;
        CHECK(mgr.prepare(8000.0, 1, 64, 1)); // maxTotalCapturedSamples = 8000
        CHECK(mgr.armCaptureRange(100, 200));
        CHECK(mgr.getArmedTargetRange().has_value());
        mgr.processCaptureBlock(makeConstantBlock(1, 64, 0.25f), true, 100);
        mgr.processCaptureBlock(makeConstantBlock(1, 36, 0.25f), true, 164);
        bool targeted = false;
        CHECK(mgr.finalizeCapture(&targeted));
        CHECK(targeted);

        // Out-of-budget request must fail without arming a stale target range
        // or discarding the un-drained finalized capture.
        CHECK(!mgr.armCaptureRange(500, 20000));
        CHECK(!mgr.getArmedTargetRange().has_value());
        CHECK(mgr.getState() == pitchnet::capture::CaptureState::Complete);
        // Invalid inverted range must also leave target range empty.
        CHECK(!mgr.armCaptureRange(500, 400));
        CHECK(!mgr.getArmedTargetRange().has_value());
        mgr.drainCapturedChunks(nullptr);
        CHECK(mgr.getState() == pitchnet::capture::CaptureState::Idle);
    }

    // L10 (Round 12): contiguous append near maxTotalCapturedSamples succeeds cleanly
    // while keeping buffer growth capped at maxTotalCapturedSamples.
    {
        pitchnet::capture::MultiRegionCaptureManager mgr;
        CHECK(mgr.prepare(8000.0, 1, 512, 1)); // maxTotalCapturedSamples = 8000
        const std::int64_t total = 8000;
        mgr.armCapture();
        std::int64_t pos = 0;
        while (pos < total)
        {
            const int n = static_cast<int>(std::min<std::int64_t>(512, total - pos));
            mgr.processCaptureBlock(makeConstantBlock(1, n, 0.2f), true, pos);
            mgr.drainCapturedChunks(nullptr);
            pos += n;
        }
        mgr.processCaptureBlock(makeConstantBlock(1, 64, 0.0f), false);
        CHECK(mgr.finalizeCapture());
        bool drained = false;
        mgr.drainCapturedChunks(nullptr, &drained);
        CHECK(drained);
        const auto snaps = mgr.getRegionSnapshots();
        CHECK(snaps.size() == 1);
        CHECK(snaps[0].startSample == 0);
        CHECK(snaps[0].endSample == total);
        CHECK(mgr.getTotalCapturedSamples() == total);
    }
}

void round13ConcurrencyAndPrepareFinalizeSafety()
{
    // HIGH 2(a): finalizeCapture() before armCapture()/armCaptureRange() preserves finalized take.
    {
        pitchnet::capture::MultiRegionCaptureManager mgr;
        CHECK(mgr.prepare(44100.0, 1, 128, 10));
        mgr.armCapture();
        mgr.processCaptureBlock(makeConstantBlock(1, 128, 0.3f), true, 0);
        mgr.processCaptureBlock(makeConstantBlock(1, 128, 0.3f), false);
        CHECK(mgr.finalizeCapture());
        bool df = false, dt = true;
        CHECK(mgr.armCaptureRange(1000, 1256, &df, &dt));
        CHECK(df && !dt);
        auto snaps = mgr.getRegionSnapshots();
        CHECK(snaps.size() == 1);
        CHECK(snaps[0].startSample == 0 && snaps[0].endSample == 128);

        mgr.processCaptureBlock(makeConstantBlock(1, 128, 0.4f), true, 1000);
        mgr.processCaptureBlock(makeConstantBlock(1, 128, 0.4f), true, 1128);
        bool targeted = false;
        CHECK(mgr.finalizeCapture(&targeted));
        CHECK(targeted);
        df = false;
        dt = false;
        mgr.armCapture(&df, &dt);
        CHECK(df && dt);
        snaps = mgr.getRegionSnapshots();
        CHECK(snaps.size() == 2);
        CHECK(snaps[1].startSample == 1000 && snaps[1].endSample == 1256);
    }

    // M5: prepare() while in CaptureState::Complete drains finalized chunks and resamples them.
    {
        pitchnet::capture::MultiRegionCaptureManager mgr;
        CHECK(mgr.prepare(44100.0, 1, 128, 10));
        CHECK(mgr.armCaptureRange(4410, 4410 + 441)); // 10ms @ 44.1 kHz
        mgr.processCaptureBlock(makeConstantBlock(1, 441, 0.25f), true, 4410);
        bool targeted = false;
        CHECK(mgr.finalizeCapture(&targeted));
        CHECK(targeted);
        bool drainedInPrepare = false;
        bool targetedInPrepare = false;
        CHECK(mgr.prepare(48000.0, 1, 128, 10, 1.0, nullptr,
                          &drainedInPrepare, &targetedInPrepare));
        CHECK(drainedInPrepare && targetedInPrepare);
        const auto snaps = mgr.getRegionSnapshots();
        CHECK(snaps.size() == 1);
        CHECK(std::abs(snaps[0].startSeconds - 0.1) < 0.002);
        CHECK(std::abs(snaps[0].endSeconds - 0.11) < 0.002);
        CHECK(std::abs(snaps[0].sampleRate - 48000.0) < 0.5);
    }

    // HIGH 1 & HIGH 2(b): concurrent audio + drainer + armer stress test.
    {
        pitchnet::capture::MultiRegionCaptureManager mgr;
        CHECK(mgr.prepare(8000.0, 1, 64, 60));
        std::atomic<bool> stop{false};
        std::thread audioThread([&]() {
            std::int64_t pos = 0;
            int iter = 0;
            auto blk = makeConstantBlock(1, 64, 0.15f);
            while (!stop.load(std::memory_order_acquire))
            {
                mgr.processCaptureBlock(blk, true, pos);
                pos += 64;
                if ((++iter % 7) == 0)
                {
                    mgr.processCaptureBlock(blk, false);
                    mgr.finalizeCapture();
                }
            }
        });
        std::thread drainThread([&]() {
            while (!stop.load(std::memory_order_acquire))
                mgr.drainCapturedChunks(nullptr);
        });
        std::thread armThread([&]() {
            int i = 0;
            while (!stop.load(std::memory_order_acquire))
            {
                if ((++i % 2) == 0)
                    mgr.armCapture();
                else
                    mgr.armCaptureRange(static_cast<std::int64_t>((i % 20) * 128),
                                        static_cast<std::int64_t>((i % 20) * 128 + 256));
                std::this_thread::yield();
            }
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        stop.store(true, std::memory_order_release);
        audioThread.join();
        drainThread.join();
        armThread.join();
        mgr.drainCapturedChunks(nullptr);
        const auto snaps = mgr.getRegionSnapshots();
        for (size_t i = 1; i < snaps.size(); ++i)
            CHECK(snaps[i].startSample >= snaps[i - 1].endSample);
    }
}

void round14PublishEpochAndClearDeserializeRace()
{
    pitchnet::capture::MultiRegionCaptureManager mgr;
    CHECK(mgr.prepare(8000.0, 1, 64, 10));
    juce::MemoryBlock archive;
    {
        mgr.armCapture();
        mgr.processCaptureBlock(makeConstantBlock(1, 128, 0.2f), true, 0);
        mgr.processCaptureBlock(makeConstantBlock(1, 64, 0.0f), false);
        CHECK(mgr.finalizeCapture());
        mgr.drainCapturedChunks(nullptr);
        juce::MemoryOutputStream out(archive, false);
        CHECK(mgr.serializeRegions(out));
    }

    std::atomic<bool> stop{false};
    std::thread publisher([&]() {
        while (!stop.load(std::memory_order_acquire))
            mgr.publishPlaybackSnapshot(8000.0);
    });
    std::thread mutator([&]() {
        int iter = 0;
        while (!stop.load(std::memory_order_acquire))
        {
            if ((++iter % 2) == 0)
            {
                mgr.clearAllRegions();
            }
            else
            {
                juce::MemoryInputStream in(archive.getData(), archive.getSize(), false);
                CHECK(mgr.deserializeRegions(in));
            }
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    stop.store(true, std::memory_order_release);
    publisher.join();
    mutator.join();

    juce::MemoryInputStream finalIn(archive.getData(), archive.getSize(), false);
    CHECK(mgr.deserializeRegions(finalIn));
    mgr.publishPlaybackSnapshot(8000.0);
    CHECK(mgr.getRegionCount() == 1);
    CHECK(mgr.hasPlaybackSnapshot());

    // Round 16: concurrent prepare() vs ingestRegionAudio() + publishPlaybackSnapshot()
    // never leaves non-empty regions silenced once both settle.
    {
        pitchnet::capture::MultiRegionCaptureManager pMgr;
        CHECK(pMgr.prepare(8000.0, 1, 64, 10));
        auto audio = makeConstantBlock(1, 128, 0.25f);
        std::atomic<bool> pStop{false};
        std::thread prepThread([&]() {
            while (!pStop.load(std::memory_order_acquire))
                pMgr.prepare(8000.0, 1, 64, 10);
        });
        std::thread ingThread([&]() {
            int k = 0;
            while (!pStop.load(std::memory_order_acquire))
            {
                pMgr.ingestRegionAudio(static_cast<std::int64_t>((k++ % 4) * 256),
                                       audio, 8000.0, /*markDirty=*/false);
                pMgr.publishPlaybackSnapshot(8000.0);
            }
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        pStop.store(true, std::memory_order_release);
        prepThread.join();
        ingThread.join();
        pMgr.publishPlaybackSnapshot(8000.0);
        CHECK(pMgr.getRegionCount() > 0);
        CHECK(pMgr.hasPlaybackSnapshot());
    }
}

void round17SinglePnmrDuplicateAndOverlapRejection()
{
    auto buildTwoRecordPnmr = [](std::int64_t s1, std::int64_t s2) {
        juce::MemoryBlock block;
        juce::MemoryOutputStream out(block, false);
        out.writeInt(static_cast<int>(pitchnet::capture::MultiRegionCaptureManager::kMultiRegionCaptureMagic));
        out.writeInt(pitchnet::capture::MultiRegionCaptureManager::kMultiRegionCaptureVersion);
        out.writeInt(2);
        const std::int64_t starts[2] = {s1, s2};
        for (int i = 0; i < 2; ++i)
        {
            out.writeInt64(starts[i]);
            out.writeDouble(48000.0);
            out.writeInt(1);
            out.writeInt(64);
            out.writeBool(false);
            out.writeInt64(static_cast<juce::int64>(i + 1));
            out.writeBool(false);
            out.writeInt(0);
            for (int k = 0; k < 64; ++k)
                out.writeFloat(0.1f);
        }
        return block;
    };

    pitchnet::capture::MultiRegionCaptureManager mgr;
    CHECK(mgr.prepare(48000.0, 1, 64, 10));

    // Duplicate startSample rejected.
    {
        auto dup = buildTwoRecordPnmr(100, 100);
        juce::MemoryInputStream in(dup.getData(), dup.getSize(), false);
        CHECK(!mgr.deserializeRegions(in));
    }
    // Overlapping records rejected.
    {
        auto overlap = buildTwoRecordPnmr(100, 140);
        juce::MemoryInputStream in(overlap.getData(), overlap.getSize(), false);
        CHECK(!mgr.deserializeRegions(in));
    }
    // Unsorted / out-of-order records rejected.
    {
        auto unsorted = buildTwoRecordPnmr(200, 100);
        juce::MemoryInputStream in(unsorted.getData(), unsorted.getSize(), false);
        CHECK(!mgr.deserializeRegions(in));
    }
    // Valid sorted disjoint records accepted.
    {
        auto valid = buildTwoRecordPnmr(100, 200);
        juce::MemoryInputStream in(valid.getData(), valid.getSize(), false);
        CHECK(mgr.deserializeRegions(in));
        CHECK(mgr.getRegionCount() == 2);
    }
}

} // namespace

int main()
{
    sparseNonContiguousCapturesAndJitterSnap();
    overlappingPunchInAndStaleGenerationRejection();
    targetedRangeCaptureClipsAndAutoFinalizes();
    sparsePlaybackGapPassthroughAndResampling();
    lockFreeSpscStressTest();
    binarySerializationRoundTripAndCorruptRejection();
    deserializeBeforePrepareAndMixedRateRejection();
    resamplingCloseRegionsPreservesMonotonicity();
    stateMachineStopRearmAndStaleFinalizeSafety();
    syncProcessedAudioSkipsDirtyAndPartialRegions();
    monoToStereoContiguousAppendDuplicatesChannel0();
    fifoWrapAroundAndOverflowDropAccounting();
    prepareRateChangeSlicesOverallocatedProcessedAudio();
    deserializeMaxBudgetRateConversionAndSnapshotInvalidation();
    finalizeGenerationGuardAndNoPostFinalizeLeak();
    aliasedPlaybackAndOverMaxChannelsRejected();
    syncProcessedAudioToleratesOneSampleRoundingMismatch();
    maxTotalCapturedSamplesBudgetRejection();
    currentAndDirtyChecksAndExtremeSampleGuards();
    round7BudgetSlackShortDropGenBoundsAndDeserializeDisarm();
    round8PrepareRaceGenZeroAndMaxRegionCap();
    round12ArmFailureCleanupAndGrowthCap();
    round13ConcurrencyAndPrepareFinalizeSafety();
    round14PublishEpochAndClearDeserializeRace();
    round17SinglePnmrDuplicateAndOverlapRejection();
    std::cout << "MultiRegionCaptureTests passed!\n";
    return 0;
}
