struct Params {
    row0: vec4<u32>,
    row1: vec4<u32>,
    row2: vec4<u32>,
    row3: vec4<u32>,
};

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var output_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;

fn p_u(index: u32) -> u32 {
    switch index {
        case 0u: { return params.row0.x; }
        case 1u: { return params.row0.y; }
        case 2u: { return params.row0.z; }
        case 3u: { return params.row0.w; }
        case 4u: { return params.row1.x; }
        case 5u: { return params.row1.y; }
        case 6u: { return params.row1.z; }
        case 7u: { return params.row1.w; }
        case 8u: { return params.row2.x; }
        case 9u: { return params.row2.y; }
        case 10u: { return params.row2.z; }
        case 11u: { return params.row2.w; }
        case 12u: { return params.row3.x; }
        case 13u: { return params.row3.y; }
        case 14u: { return params.row3.z; }
        default: { return params.row3.w; }
    }
}

fn p_i(index: u32) -> i32 {
    return bitcast<i32>(p_u(index));
}

fn p_f(index: u32) -> f32 {
    return bitcast<f32>(p_u(index));
}

fn image_dims() -> vec2<i32> {
    return vec2<i32>(i32(p_u(0)), i32(p_u(1)));
}

fn clamp_coord(coord: vec2<i32>) -> vec2<i32> {
    let limit = image_dims() - vec2<i32>(1, 1);
    return clamp(coord, vec2<i32>(0, 0), limit);
}

fn load_texel(coord: vec2<i32>) -> vec4<f32> {
    return textureLoad(input_tex, clamp_coord(coord), 0);
}

fn quantized_rgb(pixel: vec4<f32>) -> vec3<f32> {
    return round(clamp(pixel.rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0) / 255.0;
}

fn brightness(pixel: vec4<f32>) -> f32 {
    return dot(quantized_rgb(pixel), vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn saturation(pixel: vec4<f32>) -> f32 {
    let rgb = quantized_rgb(pixel);
    let max_channel = max(rgb.r, max(rgb.g, rgb.b));
    let min_channel = min(rgb.r, min(rgb.g, rgb.b));
    if max_channel <= 1e-6 {
        return 0.0;
    }
    return (max_channel - min_channel) / max_channel;
}

fn hue(pixel: vec4<f32>) -> f32 {
    let rgb = quantized_rgb(pixel);
    let r = rgb.r;
    let g = rgb.g;
    let b = rgb.b;
    let max_channel = max(r, max(g, b));
    let min_channel = min(r, min(g, b));
    let delta = max_channel - min_channel;
    if delta <= 1e-6 {
        return 0.0;
    }

    var hue_degrees = 0.0;
    if abs(max_channel - r) <= 1e-6 {
        hue_degrees = ((g - b) / delta) % 6.0;
    } else if abs(max_channel - g) <= 1e-6 {
        hue_degrees = ((b - r) / delta) + 2.0;
    } else {
        hue_degrees = ((r - g) / delta) + 4.0;
    }
    return fract(hue_degrees / 6.0);
}

fn stateless_hash(value: u32) -> u32 {
    var hashed = value;
    hashed = hashed ^ (hashed >> 16u);
    hashed = hashed * 0x7feb352du;
    hashed = hashed ^ (hashed >> 15u);
    hashed = hashed * 0x846ca68bu;
    hashed = hashed ^ (hashed >> 16u);
    return hashed;
}

fn rotate_left_u32(value: u32, bits: u32) -> u32 {
    let amount = bits & 31u;
    return (value << amount) | (value >> ((32u - amount) & 31u));
}

fn hash_triplet(seed_lo: u32, seed_hi: u32, a: u32, b: u32) -> u32 {
    let base = seed_lo ^ rotate_left_u32(seed_hi, 13u) ^ rotate_left_u32(a, 7u) ^ rotate_left_u32(b, 17u) ^ 0x9e3779b9u;
    return stateless_hash(base);
}

fn hash_to_signed_range(hash: u32, min_value: i32, max_value: i32) -> i32 {
    if min_value >= max_value {
        return min_value;
    }
    let span = u32(max_value - min_value + 1);
    return min_value + i32(hash % span);
}

fn line_coord(vertical: bool, line: u32, index: u32) -> vec2<i32> {
    if vertical {
        return vec2<i32>(i32(line), i32(index));
    }
    return vec2<i32>(i32(index), i32(line));
}

fn key_metric(pixel: vec4<f32>, key_mode: u32) -> f32 {
    if key_mode == 0u {
        return brightness(pixel);
    }
    return saturation(pixel);
}

fn sort_metric(pixel: vec4<f32>, sort_mode: u32) -> f32 {
    if sort_mode == 0u {
        return brightness(pixel);
    }
    return hue(pixel);
}

@compute @workgroup_size(8, 8, 1)
fn chromatic_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= p_u(0) || gid.y >= p_u(1) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let base = load_texel(coord);
    let delta = vec2<i32>(p_i(2), p_i(3));
    let red = load_texel(coord + delta).r;
    let blue = load_texel(coord - delta).b;
    textureStore(output_tex, coord, vec4<f32>(red, base.g, blue, base.a));
}

@compute @workgroup_size(8, 8, 1)
fn streak_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= p_u(0) || gid.y >= p_u(1) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let delta = vec2<i32>(p_i(2), p_i(3));
    let length = max(1u, p_u(4));
    let attenuation = clamp(p_f(9), 0.0, 1.0);

    var accum = vec4<f32>(0.0);
    var total = 0.0;
    var step = 0u;
    loop {
        if step >= length {
            break;
        }
        let weight = pow(attenuation, f32(step));
        let sample_coord = coord - delta * i32(step);
        accum = accum + load_texel(sample_coord) * weight;
        total = total + weight;
        step = step + 1u;
    }

    textureStore(output_tex, coord, accum / max(total, 1e-6));
}

@compute @workgroup_size(8, 8, 1)
fn glitch_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= p_u(0) || gid.y >= p_u(1) {
        return;
    }

    let x = gid.x;
    let y = gid.y;
    let seed_lo = p_u(13);
    let seed_hi = p_u(14);
    let intensity = p_f(10);
    let jitter_amount = i32(p_f(11) * 12.0);

    let row_hash = hash_triplet(seed_lo, seed_hi, y, 0u);
    let row_value = (f32(row_hash) / 4294967295.0) - 0.5;
    let row_offset = i32(row_value * intensity * 24.0);
    let jitter_hash = hash_triplet(seed_lo, seed_hi, y, x ^ 0x9e3779b9u);
    let noise_hash = hash_triplet(seed_lo ^ 0x85ebca6bu, seed_hi, y, x);
    let jitter_offset = hash_to_signed_range(jitter_hash, -jitter_amount, jitter_amount);
    let source = load_texel(vec2<i32>(i32(x) + row_offset + jitter_offset, i32(y)));

    let noise = i32(round(((f32(noise_hash) / 4294967295.0) * intensity * 64.0) - 32.0));
    var green = clamp(i32(round(source.g * 255.0)) + noise, 0, 255);
    var blue = clamp(i32(round(source.b * 255.0)) - (noise / 2), 0, 255);

    textureStore(
        output_tex,
        vec2<i32>(i32(x), i32(y)),
        vec4<f32>(source.r, f32(green) / 255.0, f32(blue) / 255.0, source.a),
    );
}

@compute @workgroup_size(64, 1, 1)
fn pixel_sort_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let vertical = p_u(7) != 0u;
    let line_count = select(p_u(1), p_u(0), vertical);
    let line_length = select(p_u(0), p_u(1), vertical);
    if gid.x >= line_count {
        return;
    }

    let threshold = clamp(p_f(12), 0.0, 1.0);
    let max_span = max(2u, min(p_u(4), 256u));
    let sort_mode = p_u(5);
    let key_mode = p_u(6);

    var segment_pixels: array<vec4<f32>, 256>;
    var segment_metrics: array<f32, 256>;
    var cursor = 0u;

    loop {
        if cursor >= line_length {
            break;
        }

        loop {
            if cursor >= line_length {
                break;
            }
            let pixel = load_texel(line_coord(vertical, gid.x, cursor));
            if key_metric(pixel, key_mode) >= threshold {
                break;
            }
            textureStore(output_tex, line_coord(vertical, gid.x, cursor), pixel);
            cursor = cursor + 1u;
        }

        if cursor >= line_length {
            break;
        }

        let start = cursor;
        var end = start;

        loop {
            if end >= line_length || (end - start) >= max_span {
                break;
            }
            let pixel = load_texel(line_coord(vertical, gid.x, end));
            if key_metric(pixel, key_mode) < threshold {
                break;
            }
            let segment_index = end - start;
            segment_pixels[segment_index] = pixel;
            segment_metrics[segment_index] = sort_metric(pixel, sort_mode);
            end = end + 1u;
        }

        let segment_length = end - start;
        if segment_length > 1u {
            var pass_index = 0u;
            loop {
                if pass_index >= segment_length {
                    break;
                }
                var index = 0u;
                loop {
                    if index + 1u >= segment_length - pass_index {
                        break;
                    }
                    if segment_metrics[index] > segment_metrics[index + 1u] {
                        let metric_swap = segment_metrics[index];
                        segment_metrics[index] = segment_metrics[index + 1u];
                        segment_metrics[index + 1u] = metric_swap;

                        let pixel_swap = segment_pixels[index];
                        segment_pixels[index] = segment_pixels[index + 1u];
                        segment_pixels[index + 1u] = pixel_swap;
                    }
                    index = index + 1u;
                }
                pass_index = pass_index + 1u;
            }
        }

        var segment_index = 0u;
        loop {
            if segment_index >= segment_length {
                break;
            }
            textureStore(
                output_tex,
                line_coord(vertical, gid.x, start + segment_index),
                segment_pixels[segment_index],
            );
            segment_index = segment_index + 1u;
        }

        if end < line_length {
            textureStore(
                output_tex,
                line_coord(vertical, gid.x, end),
                load_texel(line_coord(vertical, gid.x, end)),
            );
            cursor = end + 1u;
        } else {
            cursor = end;
        }
    }
}
