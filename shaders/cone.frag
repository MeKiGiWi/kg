#version 450
layout(location=0) in vec3 fragWorldPos;
layout(location=1) in vec3 fragNormal;
layout(location=2) in vec3 fragColor;
layout(location=3) in vec2 fragUv;
layout(location=0) out vec4 outColor;
layout(set=2,binding=0) uniform sampler2D albedoMap;
layout(set=2,binding=1) uniform sampler2D specularMap;
layout(set=2,binding=2) uniform sampler2D emissiveMap;
layout(set=0,binding=3) uniform sampler2DShadow directionalShadowMap;
layout(set=0,binding=4) uniform sampler2DShadow spotlightShadowMap;
layout(push_constant) uniform Effect { vec4 settings; vec4 levels; } effect;

layout(set=0,binding=0,std140) uniform Scene {
    mat4 viewProjection;
    vec4 cameraPosition;
    vec4 ambient;
    vec4 directionalDirection;
    vec4 directionalColorIntensity;
    uvec4 lightCounts;
    vec4 materialMaps;
    mat4 directionalLightVP;
    mat4 spotlightLightVP;
    uvec4 shadowFlags;
    vec4 shadowBias;
} scene;

struct PointLight {
    vec4 position;
    vec4 colorIntensity;
};
layout(set=0,binding=1,std430) readonly buffer PointBuffer {
    PointLight data[];
} points;

struct SpotLight {
    vec4 position;
    vec4 directionInnerCos;
    vec4 colorIntensity;
    vec4 outerCos;
};
layout(set=0,binding=2,std430) readonly buffer SpotBuffer {
    SpotLight data[];
} spots;

layout(set=1,binding=0,std140) uniform Model {
    mat4 model;
    mat4 normalMatrix;
    vec4 albedo;
    vec4 specularShininess;
} objectData;

vec3 blinnPhong(vec3 L, vec3 radiance, vec3 N, vec3 V, vec3 albedo, float specularMask) {
    float diffuse = max(dot(N, L), 0.0);
    float spec = 0.0;
    if (scene.lightCounts.w != 0u && diffuse > 0.0) {
        vec3 H = normalize(L + V);
        spec = pow(max(dot(N, H), 0.0), objectData.specularShininess.a);
    }
    vec3 baseColor = albedo * objectData.albedo.rgb * fragColor;
    return radiance * (baseColor * diffuse + objectData.specularShininess.rgb * spec * specularMask);
}

float shadowVisibility(mat4 lightVP, sampler2DShadow shadowMap, float bias) {
    vec4 clip = lightVP * vec4(fragWorldPos, 1.0);
    if (clip.w <= 0.0) return 1.0;
    vec3 projected = clip.xyz / clip.w;
    if (projected.x < -1.0 || projected.x > 1.0 || projected.y < -1.0 || projected.y > 1.0 || projected.z < 0.0 || projected.z > 1.0) return 1.0;
    vec2 uv = projected.xy * 0.5 + 0.5;
    return texture(shadowMap, vec3(uv, projected.z - bias));
}

void main() {
    vec3 N = normalize(fragNormal);
    vec3 V = normalize(scene.cameraPosition.xyz - fragWorldPos);
    vec2 uv = fragUv;
    float time = effect.settings.y * effect.settings.w;
    if (effect.settings.x > 0.5) {
        float amplitude = effect.settings.z;
        /* 
        uv.x += amplitude * (sin(fragUv.y * 8.0 + time * 1.7) + 0.45 * sin(fragUv.y * 17.0 - time * 0.9));
        uv.y += amplitude * (cos(fragUv.x * 7.0 - time * 1.3) + 0.4 * sin(fragUv.x * 15.0 + time));
        uv += amplitude * 0.22 * vec2(sin((fragUv.x + fragUv.y) * 10.0 + time), cos((fragUv.x - fragUv.y) * 9.0 - time));
        */
        // 
        vec2 tileUv = fract(fragUv);
        vec2 centeredUv = tileUv - 0.5;
        float radius = length(centeredUv);
        float twist = amplitude * (1.0 - smoothstep(0.0, 0.72, radius)) * 6.0;
        float angle = time + twist;
        mat2 rotation = mat2(cos(angle), -sin(angle), sin(angle), cos(angle));
        uv = floor(fragUv) + rotation * centeredUv + 0.5;
    }
    vec3 texel = texture(albedoMap, uv).rgb;
    float specularMask = texture(specularMap, fragUv).r * scene.materialMaps.y;
    if (scene.materialMaps.x < 0.5) specularMask = 1.0;
    if (effect.settings.x > 0.5) {
        float split = effect.levels.x * (0.5 + 0.5 * sin(time));
        vec3 r = texture(albedoMap, uv + vec2(split, 0.0)).rgb;
        vec3 g = texture(albedoMap, uv).rgb;
        vec3 b = texture(albedoMap, uv - vec2(split, 0.0)).rgb;
        texel = vec3(r.r, g.g, b.b);
        vec3 rainbow = 0.5 + 0.5 * cos(time * 0.5 + fragWorldPos.xyx + vec3(0.0, 2.1, 4.2));
        texel *= mix(vec3(1.0), rainbow, clamp(effect.levels.y, 0.0, 1.0));
    }
    vec3 result = texel * objectData.albedo.rgb * fragColor * scene.ambient.rgb * scene.ambient.a;

    if (gl_FrontFacing && scene.lightCounts.z != 0u) {
        vec3 L = normalize(-scene.directionalDirection.xyz);
        float visibility = scene.shadowFlags.x != 0u ? shadowVisibility(scene.directionalLightVP, directionalShadowMap, scene.shadowBias.x) : 1.0;
        result += blinnPhong(L,
            scene.directionalColorIntensity.rgb * scene.directionalColorIntensity.a * visibility, N, V, texel, specularMask);
    }

    for (uint i = 0u; gl_FrontFacing && i < scene.lightCounts.x; ++i) {
        vec3 offset = points.data[i].position.xyz - fragWorldPos;
        float r2 = max(dot(offset, offset), 0.05);
        vec3 L = normalize(offset);
        vec3 radiance = points.data[i].colorIntensity.rgb *
                        (points.data[i].colorIntensity.a / r2);
        result += blinnPhong(L, radiance, N, V, texel, specularMask);
    }

    for (uint i = 0u; gl_FrontFacing && i < scene.lightCounts.y; ++i) {
        vec3 offset = spots.data[i].position.xyz - fragWorldPos;
        float r2 = max(dot(offset, offset), 0.05);
        vec3 L = normalize(offset);
        vec3 direction = normalize(spots.data[i].directionInnerCos.xyz);
        float theta = dot(-L, direction);
        float inner = spots.data[i].directionInnerCos.w;
        float outer = spots.data[i].outerCos.x;
        float edge = smoothstep(outer, max(inner, outer + 0.00001), theta);
        float visibility = (scene.shadowFlags.y != 0u && i == scene.shadowFlags.z)
            ? shadowVisibility(scene.spotlightLightVP, spotlightShadowMap, scene.shadowBias.y) : 1.0;
        vec3 radiance = spots.data[i].colorIntensity.rgb *
                        (spots.data[i].colorIntensity.a * edge * visibility / r2);
        result += blinnPhong(L, radiance, N, V, texel, specularMask);
    }
    result += texture(emissiveMap, fragUv).rgb * scene.materialMaps.z * scene.materialMaps.w;
    result = result / (result + vec3(1.0));
    outColor = vec4(result, 1.0);
}
