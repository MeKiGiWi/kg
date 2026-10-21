#version 450
layout(location = 0) in vec3 fragColor;
layout(location = 1) noperspective in vec3 fragBary;
layout(location = 0) out vec4 outColor;

void main() {
    vec3 edge = smoothstep(
        vec3(0.0),
        fwidth(fragBary) * 1.5,
        fragBary
    );

    float fill = min(edge.x, min(edge.y, edge.z));

    outColor = vec4(fragColor * fill, 1.0);
}
