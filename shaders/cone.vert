#version 450
layout(location=0) in vec3 inPosition;
layout(location=1) in vec3 inColor;
layout(location=2) in vec3 inNormal;
layout(location=3) in vec2 inUv;
layout(location=0) out vec3 fragWorldPos;
layout(location=1) out vec3 fragNormal;
layout(location=2) out vec3 fragColor;
layout(location=3) out vec2 fragUv;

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

layout(set=1,binding=0,std140) uniform Model {
    mat4 model;
    mat4 normalMatrix;
    vec4 albedo;
    vec4 specularShininess;
} objectData;

void main() {
    vec4 worldPos = objectData.model * vec4(inPosition, 1.0);
    fragWorldPos = worldPos.xyz;
    fragNormal = normalize(mat3(objectData.normalMatrix) * inNormal);
    fragColor = inColor;
    fragUv = inUv;
    gl_Position = scene.viewProjection * worldPos;
}
