#version 450
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inColor;
layout(location = 0) out vec3 fragColor;
layout(location = 1) noperspective out vec3 fragBary;

layout(push_constant) uniform PushConstants {
    mat4 mvp;
    vec4 tint;
} pc;

layout(set = 0, binding = 0) uniform ObjectColor {
    vec4 color;
} objectData;

void main() {
    gl_Position = pc.mvp * vec4(inPosition, 1.0);

    fragColor = inColor * pc.tint.rgb * objectData.color.rgb;

    int corner = gl_VertexIndex % 3;

    if (corner == 0)
        fragBary = vec3(1.0, 0.0, 0.0);
    else if (corner == 1)
        fragBary = vec3(0.0, 1.0, 0.0);
    else
        fragBary = vec3(0.0, 0.0, 1.0);
}
