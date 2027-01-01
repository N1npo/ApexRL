"""GLSL 1.20 compatibility shaders for Practice."""

CAR = """#version 120
uniform sampler2D car;
uniform vec4 params;
float hit(vec2 uv,vec2 x,vec2 y,float r) {
 float q=floor(.707*r+.5);
 vec2 a=(x+y)*q,b=(x-y)*q;
 float m=max(texture2D(car,uv+x*r).a,texture2D(car,uv-x*r).a);
 m=max(m,max(texture2D(car,uv+y*r).a,texture2D(car,uv-y*r).a));
 m=max(m,max(texture2D(car,uv+a).a,texture2D(car,uv-a).a));
 m=max(m,max(texture2D(car,uv+b).a,texture2D(car,uv-b).a));
 return step(.433,m);
}
void main(){
 vec2 uv=gl_TexCoord[0].xy;
 vec4 body=texture2D(car,uv);
 if(params.z>0.){
 vec2 x=dFdx(uv),y=dFdy(uv);
 float inner=hit(uv,x,y,params.z),outer=hit(uv,x,y,params.z+1.);
 vec4 line=mix(vec4(.086,.11,.153,1.)*outer,vec4(gl_Color.rgb,1.),inner);
 body+=line*(1.-body.a);
 }
 gl_FragColor=body*params.w;
}"""

MARK_VERTEX = """#version 120
uniform vec4 params;
varying vec2 uv;
varying float lateral;
void main(){
    gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex;
    uv = (gl_Vertex.xy - params.xy) * params.zw;
    lateral = gl_Color.r * 2. - 1.;
    gl_FrontColor = gl_Color;
}
"""

MARK_FRAGMENT = """#version 120
uniform sampler2D ground;
varying vec2 uv;
varying float lateral;
void main(){
    float material = floor(texture2D(ground, uv).r * 255. + .5);
    if(any(lessThan(uv,vec2(0.))) || any(greaterThanEqual(uv,vec2(1.)))) material = 2.;
    if(material < .5) discard;
    vec4 ink = material < 1.5 ? vec4(19.,18.,19.,200.) :
               material < 2.5 ? vec4(73.,57.,28.,120.) : vec4(128.,100.,68.,160.);
    float edge = max(.001, gl_Color.g);
    float coverage = clamp((1. - abs(lateral))/edge, 0., 1.);
    ink.a *= coverage * gl_Color.a;
    gl_FragColor = ink / 255.;
}
"""
