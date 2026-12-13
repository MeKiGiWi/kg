#version 450
layout(location=0) in vec3 inPosition;
layout(set=1,binding=0,std140) uniform Model {
    mat4 model;
    mat4 normalMatrix;
    vec4 albedo;
    vec4 specularShininess;
} objectData;
layout(push_constant) uniform ShadowPass { mat4 lightViewProjection; } shadowPass;
void main() {
    gl_Position = shadowPass.lightViewProjection * objectData.model * vec4(inPosition, 1.0);
}
