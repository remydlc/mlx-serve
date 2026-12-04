// The hyper-connection read in ONE launch: the norm/down threadgroups, then the up/mix threadgroups, which wait
// on a counter for every down partial. A threadgroup's role is its arrival ticket, taken once it is resident, not its
// grid position: a waiter's ticket comes after every producer's, so every producer has started and, being resident,
// finishes. No device has to hold the whole grid at once. `cnt` [8] u32, one per launch, starts at zero:
// [0] down groups done, [1] up groups done, [2] tickets.
device atomic_uint* hc_ctr = (device atomic_uint*)(cnt);
// What one threadgroup writes and another reads goes through coherent pointers, so no core reads a stale line of it.
device coherent(device) T* hc_xn = (device coherent(device) T*)(xn_out);
device coherent(device) float* hc_parts = (device coherent(device) float*)(parts_out);
threadgroup uint hc_ticket;
if (thread_index_in_threadgroup == 0) hc_ticket = atomic_fetch_add_explicit(&hc_ctr[2], 1u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint hc_role = hc_ticket;
if (hc_role < uint(NND * ROWS)) {{
  const uint3 hc_nd_pos = uint3(0u, hc_role % uint(NND), hc_role / uint(NND));
#define threadgroup_position_in_grid hc_nd_pos
#undef HC_OUT
#define HC_OUT device coherent(device)
#define xn_out hc_xn
#define parts_out hc_parts
{s}
#undef threadgroup_position_in_grid
#undef xn_out
#undef parts_out
  threadgroup_barrier(mem_flags::mem_device);
  if (thread_index_in_threadgroup == 0) {{
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    atomic_fetch_add_explicit(&hc_ctr[0], 1u, memory_order_relaxed);
  }}
}} else {{
  const uint3 hc_up_pos = uint3(hc_role - uint(NND * ROWS), 0u, 0u);
#define threadgroup_position_in_grid hc_up_pos
#define parts_in hc_parts
#define xn_in hc_xn
#undef HC_UP_AWAIT
#define HC_UP_AWAIT \
  if (thread_index_in_threadgroup == 0) {{ \
    while (atomic_load_explicit(&hc_ctr[0], memory_order_relaxed) < uint(NND * ROWS)) {{}} \
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); \
  }} \
  threadgroup_barrier(mem_flags::mem_device);
{s}
#undef threadgroup_position_in_grid
#undef parts_in
#undef xn_in
  threadgroup_barrier(mem_flags::mem_device);
  if (thread_index_in_threadgroup == 0 && atomic_fetch_add_explicit(&hc_ctr[1], 1u, memory_order_relaxed) == uint(NUP) - 1u) {{
    atomic_store_explicit(&hc_ctr[0], 0u, memory_order_relaxed);
    atomic_store_explicit(&hc_ctr[1], 0u, memory_order_relaxed);
    atomic_store_explicit(&hc_ctr[2], 0u, memory_order_relaxed);
  }}
}}
