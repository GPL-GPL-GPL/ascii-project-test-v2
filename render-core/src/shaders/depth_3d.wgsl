struct Params {
    row0: vec4<u32>,
    row1: vec4<u32>,
    row2: vec4<u32>,
    row3: vec4<u32>,
};

@group(0) @binding(0) var color_tex: texture_2d<f32>;
@group(0) @binding(1) var depth_tex: texture_2d<f32>;
@group(0) @binding(2) var output_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<uniform> params: Params;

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

fn p_f(index: u32) -> f32 {
    return bitcast<f32>(p_u(index));
}

fn image_dims() -> vec2<i32> {
    return vec2<i32>(i32(p_u(0)), i32(p_u(1)));
}

fn clamp_coord(coord: vec2<i32>) -> vec2<i32> {
    return clamp(coord, vec2<i32>(0, 0), image_dims() - vec2<i32>(1, 1));
}

fn load_color(coord: vec2<i32>) -> vec4<f32> {
    return textureLoad(color_tex, clamp_coord(coord), 0);
}

fn load_depth(coord: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, clamp_coord(coord), 0).r;
}

@compute @workgroup_size(8, 8, 1)
fn depth_extrude_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= p_u(0) || gid.y >= p_u(1) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let depth_value = clamp(load_depth(coord), 0.0, 1.0);
    let yaw_offset = sin(radians(p_f(2))) * p_f(8) * 0.08;
    let pitch_offset = sin(radians(p_f(3))) * p_f(8) * 0.08;
    let distance_scale = clamp(1.0 / max(p_f(4), 0.5), 0.3, 2.0);
    let pan_x = p_f(5) * 64.0;
    let pan_y = p_f(6) * 64.0;
    let source = vec2<f32>(
        f32(coord.x) - (yaw_offset * depth_value * distance_scale) - pan_x,
        f32(coord.y) - (pitch_offset * depth_value * distance_scale) - pan_y,
    );
    let shade = 0.75 + depth_value * p_f(7) * 0.4;
    let sampled = load_color(vec2<i32>(i32(round(source.x)), i32(round(source.y))));
    textureStore(
        output_tex,
        coord,
        vec4<f32>(sampled.rgb * shade, sampled.a),
    );
}

@compute @workgroup_size(8, 8, 1)
fn depth_parallax_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= p_u(0) || gid.y >= p_u(1) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let depth_value = clamp(load_depth(coord), 0.0, 1.0);
    let layers = max(1u, p_u(9));
    let layer = min(layers - 1u, u32(floor(depth_value * f32(layers))));
    let layer_factor = f32(layer + 1u) / f32(layers);
    let shift_x = sin(radians(p_f(2))) * p_f(7) * 18.0 * layer_factor + p_f(5) * 48.0 * layer_factor;
    let shift_y = sin(radians(p_f(3))) * p_f(7) * 18.0 * layer_factor + p_f(6) * 48.0 * layer_factor;
    let sampled = load_color(vec2<i32>(
        i32(round(f32(coord.x) - shift_x)),
        i32(round(f32(coord.y) - shift_y)),
    ));
    textureStore(output_tex, coord, sampled);
}
