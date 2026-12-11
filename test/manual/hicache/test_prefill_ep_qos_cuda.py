"""Single-GPU HiCache QoS regressions; no model or distributed setup needed."""

import multiprocessing
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


_HAS_CUDA = (
    torch is not None and torch.version.cuda is not None and torch.cuda.is_available()
)
_HOST_GUARD = 255
_DEVICE_GUARD = 254


def _pointer_table(layers, device, *, address_delta=0):
    addresses = [x.data_ptr() + address_delta for x in layers]
    return torch.tensor(addresses, dtype=torch.uint64, device=device)


def _exercise_pause_resume():
    from sglang.jit_kernel.hicache_qos import HiCacheQosSignal

    device = torch.device("cuda", torch.cuda.current_device())
    control = torch.cuda.Stream(device=device)
    transfer = torch.cuda.Stream(device=device)
    signal = HiCacheQosSignal(device)
    width = 128
    host = torch.empty((1, width), dtype=torch.uint8, pin_memory=True)
    gpu = torch.empty(host.shape, dtype=host.dtype, device=device)
    host_ptrs = _pointer_table(
        [host], device, address_delta=signal.mapped_host_address(host) - host.data_ptr()
    )
    gpu_ptrs = _pointer_table([gpu], device)
    indices = torch.zeros(1, dtype=torch.int64, device=device)
    args = dict(
        src_indices=indices,
        dst_indices=indices,
        item_bytes=width,
        src_stride_bytes=width,
        dst_stride_bytes=width,
        vectorized=True,
    )

    def load():
        signal.load_layer(src=host, dst=gpu, **args)

    def offload():
        signal.offload_all(src_ptrs=gpu_ptrs, dst_ptrs=host_ptrs, **args)

    # Warm JIT, both kernel entry points, and CUDA's independent delay kernel.
    signal.write(False)
    host.fill_(17)
    load()
    offload()
    torch.cuda._sleep(1)
    torch.cuda.synchronize(device)

    for copy, src, dst in ((load, host, gpu), (offload, gpu, host)):
        src.fill_(37)
        dst.fill_(0)
        initialized = torch.cuda.current_stream(device).record_event()
        armed = torch.cuda.Event()
        started = torch.cuda.Event()
        held, done, deadline = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        with torch.cuda.stream(control):
            control.wait_event(initialized)
            signal.write(True)
            armed.record()
        with torch.cuda.stream(transfer):
            transfer.wait_event(armed)
            started.record()
            copy()
            done.record()
        with torch.cuda.stream(control):
            control.wait_event(started)  # Never wait for the *paused copy* here.
            torch.cuda._sleep(20_000_000)
            held.record()
            signal.write(False)
            torch.cuda._sleep(60_000_000)
            deadline.record()

        # Check event *order*, not throughput. The first marker gives this one-row
        # copy a chance to expose an ignored PAUSE. The second is deliberately
        # well before the ~1s (or longer) fail-open: a lost RESUME must not pass.
        deadline.synchronize()
        done.synchronize()
        if held.elapsed_time(done) <= 0:
            raise AssertionError(f"{copy.__name__}: copy finished while paused")
        if done.elapsed_time(deadline) <= 0:
            raise AssertionError(f"{copy.__name__}: copy did not observe RESUME")
        torch.testing.assert_close(dst.cpu(), torch.full_like(host, 37))


@unittest.skipUnless(_HAS_CUDA, "requires PyTorch with an available NVIDIA CUDA GPU")
class TestPrefillEpQosCuda(unittest.TestCase):
    def _check_transfers(self, vectorized, index_dtype, empty=False, width=None):
        from sglang.jit_kernel.hicache_qos import HiCacheQosSignal

        device = torch.device("cuda", torch.cuda.current_device())
        signal = HiCacheQosSignal(device)
        signal.write(False)
        if width is None:
            width = 128 if vectorized else 40  # generic: 8-byte aligned, not 16
        rows = 9
        slots = (2, 0, 3)  # page_first; physical slot 1 is never in the pointer table
        host = torch.full(
            (rows, 4, width + 16), _HOST_GUARD, dtype=torch.uint8, pin_memory=True
        )
        host_refs = [host[:, slot, :width] for slot in slots]
        # Separate allocations, with a different row stride from the host. Keep
        # padding and an extra guard row in the full-buffer comparisons below.
        initial = [
            ((torch.arange((rows + layer) * (width + 32)) + 41 * layer) % 251)
            .to(torch.uint8)
            .reshape(rows + layer, width + 32)
            for layer in range(len(slots))
        ]
        gpu = [t.to(device) for t in initial]
        gpu_refs = [t[:, :width] for t in gpu]
        # Pinned host memory may have a different device-visible base address.
        host_ptrs = _pointer_table(
            host_refs,
            device,
            address_delta=signal.mapped_host_address(host) - host.data_ptr(),
        )
        gpu_ptrs = _pointer_table(gpu_refs, device)
        host_stride = host_refs[0].stride(0)  # uint8: elements == bytes
        gpu_stride = gpu_refs[0].stride(0)

        def indices(values):
            return torch.tensor(values, dtype=index_dtype, device=device)

        src_rows, host_rows, dst_rows = (
            ([], [], []) if empty else ([8, 0, 5], [3, 8, 1], [6, 2, 0])
        )
        expected_host = host.clone()
        for layer, slot in enumerate(slots):
            for s, h in zip(src_rows, host_rows):
                expected_host[h, slot, :width] = initial[layer][s, :width]
        h_idx = indices(host_rows)
        s_idx = indices(src_rows)
        signal.offload_all(
            src_ptrs=gpu_ptrs,
            dst_ptrs=host_ptrs,
            src_indices=s_idx,
            dst_indices=h_idx,
            item_bytes=width,
            src_stride_bytes=gpu_stride,
            dst_stride_bytes=host_stride,
            vectorized=vectorized,
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(host, expected_host)

        d_idx = indices(dst_rows)
        expected_gpu = [torch.full_like(t, _DEVICE_GUARD) for t in initial]
        for layer, slot in enumerate(slots):
            gpu[layer].fill_(_DEVICE_GUARD)
            signal.load_layer(
                src=host_refs[layer],
                dst=gpu_refs[layer],
                src_indices=h_idx,
                dst_indices=d_idx,
                item_bytes=width,
                src_stride_bytes=host_stride,
                dst_stride_bytes=gpu_stride,
                vectorized=vectorized,
            )
            for h, d in zip(host_rows, dst_rows):
                expected_gpu[layer][d, :width] = expected_host[h, slot, :width]
        torch.cuda.synchronize(device)
        for actual, expected in zip(gpu, expected_gpu):
            torch.testing.assert_close(actual.cpu(), expected)

    def test_sparse_and_empty_transfers(self):
        for vectorized in (False, True):
            for dtype in (torch.int32, torch.int64):
                for empty in (False, True):
                    with self.subTest(vectorized=vectorized, dtype=dtype, empty=empty):
                        self._check_transfers(vectorized, dtype, empty)
        # Exercise both a full 4-KiB checkpoint tile and its partial last tile,
        # as well as all three native vector unroll specializations.
        for vectorized, width in ((False, 4104), (True, 768), (True, 4224)):
            with self.subTest(vectorized=vectorized, width=width):
                self._check_transfers(vectorized, torch.int64, width=width)

    def test_pause_resume_on_independent_streams(self):
        # Even a broken watchdog or a synchronous launch must fail, not wedge
        # unittest (including CUDA context teardown). Never fork a CUDA context.
        proc = multiprocessing.get_context("spawn").Process(
            target=_exercise_pause_resume
        )
        proc.start()
        try:
            proc.join(180)  # includes a possible cold JIT build
            self.assertFalse(proc.is_alive(), "GPU pause/resume worker timed out")
            self.assertEqual(proc.exitcode, 0, "GPU pause/resume worker failed")
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join(5)


if __name__ == "__main__":
    unittest.main()
