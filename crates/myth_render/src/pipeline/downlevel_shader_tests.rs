//! The downlevel (WebGL2) shader variant must validate without storage
//! buffers, compute or cube arrays, and translate to GLSL ES 3.00 exactly as
//! wgpu-hal's GLES backend does on WebGL2. The full-tier variant is untouched.

use crate::core::gpu::downlevel_global_binding_wgsl;
use crate::pipeline::shader_gen::{ShaderCompilationOptions, ShaderGenerator};
use crate::pipeline::shader_manager::downlevel_shader_options;
use myth_resources::uniforms::{
    DynamicModelUniforms, PhongUniforms, PhysicalUniforms, UnlitUniforms, WgslStruct,
    scene_lighting_structs_wgsl,
};
use wgpu::naga;

fn downlevel_options(material: &str, defines: &[&str]) -> ShaderCompilationOptions {
    downlevel_options_with_group0(material, defines, &downlevel_global_binding_wgsl())
}

fn downlevel_options_with_group0(
    material: &str,
    defines: &[&str],
    group0: &str,
) -> ShaderCompilationOptions {
    let mut options = ShaderCompilationOptions::default();
    options.add_define("ALPHA_MODE", "MASK");
    options.add_define("HAS_NORMAL", "1");
    options.add_define("HAS_UV", "1");
    options.add_define("HAS_MAP", "1");
    options.add_define("MAP_UV", "");
    for define in defines {
        options.add_define(define, "1");
    }
    options.inject_code(
        "vertex_input_code",
        "struct VertexInput { @location(0) position: vec3<f32>, @location(1) normal: vec3<f32>, \
         @location(2) uv: vec2<f32>, @location(3) joints: vec4<u32>, @location(4) weights: vec4<f32>, };",
    );
    let material_struct = match material {
        "physical" => PhysicalUniforms::wgsl_struct_def("Struct_material"),
        "phong" => PhongUniforms::wgsl_struct_def("Struct_material"),
        "unlit" => UnlitUniforms::wgsl_struct_def("Struct_material"),
        _ => unreachable!(),
    };
    options.inject_code(
        "binding_code",
        format!(
            "{}\n{material_struct}\n{}\n\
             @group(1) @binding(0) var<uniform> u_material: Struct_material;\n\
             @group(1) @binding(1) var t_map: texture_2d<f32>;\n\
             @group(1) @binding(2) var s_map: sampler;\n\
             @group(2) @binding(0) var<uniform> u_model: Struct_model;\n",
            group0,
            DynamicModelUniforms::wgsl_struct_def("Struct_model"),
        ),
    );
    options.inject_code("scene_lighting_structs", scene_lighting_structs_wgsl());
    downlevel_shader_options(&options)
}

fn translate_to_webgl2(label: &str, source: &str) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("{label}: {}", error.emit_to_string(source)));
    // No storage, compute or cube-array capabilities are claimed.
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("{label}: {}", error.emit_to_string(source)));

    for global in module.global_variables.iter().map(|(_, global)| global) {
        assert!(
            !matches!(global.space, naga::AddressSpace::Storage { .. }),
            "{label}: downlevel shader declares a storage buffer {:?}",
            global.name
        );
    }

    for entry_point in &module.entry_points {
        let options = naga::back::glsl::Options {
            version: naga::back::glsl::Version::Embedded {
                version: 300,
                is_webgl: true,
            },
            writer_flags: naga::back::glsl::WriterFlags::ADJUST_COORDINATE_SPACE,
            ..naga::back::glsl::Options::default()
        };
        let pipeline_options = naga::back::glsl::PipelineOptions {
            shader_stage: entry_point.stage,
            entry_point: entry_point.name.clone(),
            multiview: None,
        };
        let policies = naga::proc::BoundsCheckPolicies {
            index: naga::proc::BoundsCheckPolicy::Unchecked,
            buffer: naga::proc::BoundsCheckPolicy::Unchecked,
            image_load: naga::proc::BoundsCheckPolicy::Unchecked,
            binding_array: naga::proc::BoundsCheckPolicy::Unchecked,
        };
        let mut output = String::new();
        naga::back::glsl::Writer::new(&mut output, &options, &pipeline_options, policies)
            .write(&module, &info)
            .unwrap_or_else(|error| {
                panic!(
                    "{label} ({:?} {}): GLSL ES 3.00 translation failed: {error}",
                    entry_point.stage, entry_point.name
                )
            });
    }
}

#[test]
fn downlevel_forward_shaders_translate_to_webgl2_glsl() {
    for material in ["physical", "phong", "unlit"] {
        for defines in [
            &[][..],
            &["HAS_SHADOWS", "RECEIVE_SHADOWS"][..],
            // Deformation and clustered defines must be stripped, not fail.
            &[
                "HAS_SKINNING",
                "SUPPORT_SKINNING",
                "HAS_MORPH_TARGETS",
                "USE_CLUSTERED_SHADING",
            ][..],
            &["USE_IBL", "HAS_SHADOWS", "RECEIVE_SHADOWS", "USE_CLEARCOAT"][..],
        ] {
            let options = downlevel_options(material, defines);
            let label = format!("{material} {defines:?}");
            let source =
                ShaderGenerator::generate_shader(&format!("entry/main/{material}"), &options);
            translate_to_webgl2(&label, &source);
        }
    }
}

#[test]
fn downlevel_depth_shaders_translate_to_webgl2_glsl() {
    for pass in ["SHADOW_PASS", "IS_PREPASS"] {
        let defines = [pass, "HAS_SKINNING", "SUPPORT_SKINNING"];
        let options = if pass == "SHADOW_PASS" {
            downlevel_options_with_group0(
                "physical",
                &defines,
                crate::graph::passes::shadow::SHADOW_BINDING_WGSL,
            )
        } else {
            downlevel_options("physical", &defines)
        };
        let source = ShaderGenerator::generate_shader("entry/utility/depth_prepass", &options);
        translate_to_webgl2(pass, &source);
    }
}

#[test]
fn downlevel_options_strip_deformation_and_mark_the_variant() {
    let mut options = ShaderCompilationOptions::default();
    for define in [
        "HAS_SKINNING",
        "SUPPORT_SKINNING",
        "HAS_MORPH_TARGETS",
        "HAS_MORPH_NORMALS",
        "HAS_MORPH_TANGENTS",
        "USE_CLUSTERED_SHADING",
        "HAS_NORMAL",
    ] {
        options.add_define(define, "1");
    }
    let downlevel = downlevel_shader_options(&options);
    let defines = downlevel.defines();
    assert!(defines.contains(crate::pipeline::shader_manager::DOWNLEVEL_SHADER_DEFINE));
    assert!(defines.contains("HAS_NORMAL"));
    for stripped in [
        "HAS_SKINNING",
        "SUPPORT_SKINNING",
        "HAS_MORPH_TARGETS",
        "HAS_MORPH_NORMALS",
        "HAS_MORPH_TANGENTS",
        "USE_CLUSTERED_SHADING",
    ] {
        assert!(!defines.contains(stripped), "{stripped} must be stripped");
    }
}

#[test]
fn full_tier_shaders_keep_storage_light_lists() {
    let mut options = ShaderCompilationOptions::default();
    options.add_define("ALPHA_MODE", "OPAQUE");
    options.add_define("HAS_NORMAL", "1");
    options.inject_code("vertex_input_code", "");
    options.inject_code("binding_code", "");
    options.inject_code("scene_lighting_structs", "");
    let source = ShaderGenerator::generate_shader("entry/main/physical", &options);
    assert!(source.contains("var<storage, read> st_local_lights: array<Struct_lights>;"));
    assert!(source.contains("var t_shadow_map_cube_array: texture_depth_cube_array;"));
    assert!(source.contains("var<uniform> u_ltc_table: LtcTable;"));
    assert!(!source.contains("array<Struct_lights, 32>"));
}

/// Downlevel text (declarations, comments, trailing template output) must
/// never reach a full-tier shader: it would change the shader-module cache
/// key and the compiled program on WebGPU / native.
#[test]
fn full_tier_shaders_contain_no_downlevel_text() {
    let variants: &[&[&str]] = &[
        &[],
        &["HAS_SHADOWS", "RECEIVE_SHADOWS"],
        &["HAS_SKINNING", "SUPPORT_SKINNING"],
        &[
            "HAS_MORPH_TARGETS",
            "HAS_MORPH_NORMALS",
            "HAS_MORPH_TANGENTS",
        ],
        &["USE_CLUSTERED_SHADING"],
        &[
            "USE_IBL",
            "USE_CLEARCOAT",
            "HAS_SHADOWS",
            "RECEIVE_SHADOWS",
            "USE_CLUSTERED_SHADING",
        ],
    ];
    let passes: &[(&str, &[&str])] = &[
        ("entry/main/physical", &[]),
        ("entry/main/phong", &[]),
        ("entry/main/unlit", &[]),
        ("entry/utility/depth_prepass", &["SHADOW_PASS"]),
        (
            "entry/utility/depth_prepass",
            &["IS_PREPASS", "OUTPUT_NORMAL"],
        ),
    ];
    for (template, pass_defines) in passes {
        for defines in variants {
            let mut options = ShaderCompilationOptions::default();
            options.add_define("ALPHA_MODE", "MASK");
            options.add_define("HAS_NORMAL", "1");
            options.add_define("HAS_UV", "1");
            for define in defines.iter().chain(pass_defines.iter()) {
                options.add_define(define, "1");
            }
            for key in [
                "vertex_input_code",
                "binding_code",
                "scene_lighting_structs",
                "clustered_lighting_structs",
            ] {
                options.inject_code(key, "");
            }
            let source = ShaderGenerator::generate_shader(template, &options);
            for marker in ["MYTH_DOWNLEVEL", "Downlevel", "downlevel", "WebGL"] {
                assert!(
                    !source.contains(marker),
                    "{template} {defines:?}: full-tier shader contains {marker:?}"
                );
            }
        }
    }
}
