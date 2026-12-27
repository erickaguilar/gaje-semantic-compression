// gemv_q4_0.wgsl — GEMV cuantizado Q4_0 residente en VRAM con reducción en shared memory
// Layout exacto de Q4_0Block (20 bytes = 5 u32):
//   w0: scale (f16 low16) | min (f16 high16)
//   w1..w4: 16 bytes = 32 nibbles intercalados (bits 4*n .. 4*n+3 -> peso m*8+n)

struct GemvQ4Uniforms {
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: GemvQ4Uniforms;
@group(0) @binding(1) var<storage, read> q4_words: array<u32>;
@group(0) @binding(2) var<storage, read> x_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

var<workgroup> partial_sums: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let row = wg_id.x;
    let tid = local_id.x;
    if (row >= params.rows) {
        return;
    }

    let bpr = params.blocks_per_row;
    let row_blk_base = row * bpr;
    var acc: f32 = 0.0;

    var blk = tid;
    while (blk < bpr) {
        let word_base = (row_blk_base + blk) * 5u;
        let sm = unpack2x16float(q4_words[word_base]);
        let sc = sm.x;
        let mn = sm.y;

        let x_base = blk * 32u;
        var sum_qx: f32 = 0.0;
        var sum_x: f32 = 0.0;

        for (var m: u32 = 0u; m < 4u; m = m + 1u) {
            let word = q4_words[word_base + 1u + m];
            let xm = x_base + m * 8u;
            for (var n: u32 = 0u; n < 8u; n = n + 1u) {
                let q = f32((word >> (n * 4u)) & 0xFu);
                let xv = x_vec[xm + n];
                sum_qx = fma(q, xv, sum_qx);
                sum_x = sum_x + xv;
            }
        }
        acc = acc + sum_qx * sc + sum_x * mn;
        blk = blk + 64u;
    }

    partial_sums[tid] = acc;
    workgroupBarrier();

    var stride: u32 = 32u;
    while (stride > 0u) {
        if (tid < stride) {
            partial_sums[tid] = partial_sums[tid] + partial_sums[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u) {
        y_out[row] = partial_sums[0];
    }
}
