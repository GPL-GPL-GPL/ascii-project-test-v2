struct CellParams {
    row0: vec4<u32>,
    row1: vec4<u32>,
    row2: vec4<u32>,
    row3: vec4<u32>,
};

struct RasterParams {
    row0: vec4<u32>,
    row1: vec4<u32>,
    row2: vec4<u32>,
    row3: vec4<u32>,
};

struct Cell {
    glyph_code: u32,
    packed_color: u32,
    reserved0: u32,
    reserved1: u32,
};

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> ramp_codes: array<u32>;
@group(0) @binding(2) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(3) var<uniform> cell_params: CellParams;

@group(1) @binding(0) var<storage, read> raster_cells: array<Cell>;
@group(1) @binding(1) var<storage, read> glyph_rows: array<u32>;
@group(1) @binding(2) var raster_out: texture_storage_2d<rgba8unorm, write>;
@group(1) @binding(3) var<uniform> raster_params: RasterParams;

fn cp_u(index: u32) -> u32 {
    switch index {
        case 0u: { return cell_params.row0.x; }
        case 1u: { return cell_params.row0.y; }
        case 2u: { return cell_params.row0.z; }
        case 3u: { return cell_params.row0.w; }
        case 4u: { return cell_params.row1.x; }
        case 5u: { return cell_params.row1.y; }
        case 6u: { return cell_params.row1.z; }
        case 7u: { return cell_params.row1.w; }
        case 8u: { return cell_params.row2.x; }
        case 9u: { return cell_params.row2.y; }
        case 10u: { return cell_params.row2.z; }
        case 11u: { return cell_params.row2.w; }
        case 12u: { return cell_params.row3.x; }
        case 13u: { return cell_params.row3.y; }
        case 14u: { return cell_params.row3.z; }
        default: { return cell_params.row3.w; }
    }
}

fn rp_u(index: u32) -> u32 {
    switch index {
        case 0u: { return raster_params.row0.x; }
        case 1u: { return raster_params.row0.y; }
        case 2u: { return raster_params.row0.z; }
        case 3u: { return raster_params.row0.w; }
        case 4u: { return raster_params.row1.x; }
        case 5u: { return raster_params.row1.y; }
        case 6u: { return raster_params.row1.z; }
        case 7u: { return raster_params.row1.w; }
        case 8u: { return raster_params.row2.x; }
        case 9u: { return raster_params.row2.y; }
        case 10u: { return raster_params.row2.z; }
        case 11u: { return raster_params.row2.w; }
        case 12u: { return raster_params.row3.x; }
        case 13u: { return raster_params.row3.y; }
        case 14u: { return raster_params.row3.z; }
        default: { return raster_params.row3.w; }
    }
}

fn brightness(pixel: vec4<f32>) -> f32 {
    return dot(pixel.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn pack_rgba(pixel: vec4<f32>) -> u32 {
    let rgba = vec4<u32>(floor(clamp(pixel, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
    return rgba.x | (rgba.y << 8u) | (rgba.z << 16u) | (rgba.w << 24u);
}

fn unpack_rgba(value: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(value & 0xffu) / 255.0,
        f32((value >> 8u) & 0xffu) / 255.0,
        f32((value >> 16u) & 0xffu) / 255.0,
        f32((value >> 24u) & 0xffu) / 255.0,
    );
}

@compute @workgroup_size(8, 8, 1)
fn ascii_cells_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cols = cp_u(2);
    let rows = cp_u(3);
    if gid.x >= cols || gid.y >= rows {
        return;
    }

    let glyph_width = max(1u, cp_u(4));
    let glyph_height = max(1u, cp_u(5));
    let invert = cp_u(6) != 0u;
    let color_mode = cp_u(7);
    let ramp_len = max(1u, cp_u(8));
    let start_x = gid.x * glyph_width;
    let start_y = gid.y * glyph_height;
    let input_width = cp_u(0);
    let input_height = cp_u(1);

    var accum = vec4<u32>(0u);
    var count = 0u;
    var sample_y = start_y;
    loop {
        if sample_y >= min(start_y + glyph_height, input_height) {
            break;
        }
        var sample_x = start_x;
        loop {
            if sample_x >= min(start_x + glyph_width, input_width) {
                break;
            }
            let sample = textureLoad(input_tex, vec2<i32>(i32(sample_x), i32(sample_y)), 0);
            let sample_u8 = vec4<u32>(round(clamp(sample, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
            accum = accum + sample_u8;
            count = count + 1u;
            sample_x = sample_x + 1u;
        }
        sample_y = sample_y + 1u;
    }

    let safe_count = max(count, 1u);
    let average_u8 = vec4<u32>(
        accum.x / safe_count,
        accum.y / safe_count,
        accum.z / safe_count,
        255u,
    );
    let quantized = vec4<f32>(
        f32(average_u8.x) / 255.0,
        f32(average_u8.y) / 255.0,
        f32(average_u8.z) / 255.0,
        1.0,
    );
    let luminance = brightness(quantized);
    let ramp_index = min(
        u32(round(luminance * f32(ramp_len - 1u))),
        ramp_len - 1u,
    );
    let glyph_code = ramp_codes[ramp_index];

    var draw_color = quantized;
    if color_mode == 0u {
        let value = select(luminance, 1.0 - luminance, invert);
        let mono = floor(clamp(value, 0.0, 1.0) * 255.0) / 255.0;
        draw_color = vec4<f32>(mono, mono, mono, 1.0);
    } else {
        draw_color = vec4<f32>(quantized.rgb, 1.0);
    }

    let cell_index = gid.y * cols + gid.x;
    cells[cell_index].glyph_code = glyph_code;
    cells[cell_index].packed_color = pack_rgba(draw_color);
    cells[cell_index].reserved0 = 0u;
    cells[cell_index].reserved1 = 0u;
}

@compute @workgroup_size(8, 8, 1)
fn ascii_raster_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = rp_u(0);
    let height = rp_u(1);
    if gid.x >= width || gid.y >= height {
        return;
    }

    let cols = rp_u(2);
    let invert = rp_u(4) != 0u;
    let cell_x = gid.x / 8u;
    let cell_y = gid.y / 8u;
    let cell_index = cell_y * cols + cell_x;
    let glyph_code = raster_cells[cell_index].glyph_code;
    let color = unpack_rgba(raster_cells[cell_index].packed_color);
    let glyph_row = gid.y % 8u;
    let glyph_col = gid.x % 8u;
    let row_bits = glyph_rows[glyph_code * 8u + glyph_row];
    let is_set = ((row_bits >> glyph_col) & 1u) == 1u;
    let should_paint = select(is_set, !is_set, invert);
    let pixel = select(vec4<f32>(8.0 / 255.0, 8.0 / 255.0, 10.0 / 255.0, 1.0), color, should_paint);
    textureStore(raster_out, vec2<i32>(i32(gid.x), i32(gid.y)), pixel);
}
