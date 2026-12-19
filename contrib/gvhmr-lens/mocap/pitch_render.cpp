#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
struct V{float x,y,z;
 V operator+(V t)const{return{x+t.x,y+t.y,z+t.z};}
 V operator-(V t)const{return{x-t.x,y-t.y,z-t.z};}
 V operator*(float t)const{return{x*t,y*t,z*t};}
 float dot(V t)const{return x*t.x+y*t.y+z*t.z;}
 V cross(V t)const{return{y*t.z-z*t.y,z*t.x-x*t.z,x*t.y-y*t.x};}
 V norm()const{return *this*(1.f/sqrtf(dot(*this)+1e-18f));}
};
extern "C" void render(unsigned char* im,int w,int h,const V* v,int m,const int* f,int n,float cx,float cy,float scale){
 vector<V> ns(m),pos(m); vector<float> depth(w*h,100);
 for(int i=0;i<m;i++)pos[i]={cx+v[i].z*scale,cy-v[i].y*scale,v[i].x};
 for(int i=0;i<n*3;i+=3){int a=f[i],b=f[i+1],c=f[i+2]; V u=(v[b]-v[a]).cross(v[c]-v[a]); for(int k:{a,b,c})ns[k]=ns[k]+u;}
 for(auto& l:ns)l=l.norm();
 const V key=V{-.52f,.73f,-.58f}.norm(), half=V{-1.52f,.73f,-.58f}.norm(),rim=V{.37f,.3f,.94f}.norm(), fill=V{-.63f,-.77f,-.15f}.norm();
 for(int i=0;i<n*3;i+=3){
 int a=f[i],b=f[i+1],c=f[i+2];V p=pos[a],q=pos[b],r=pos[c],u=q-p,t=r-p;
 float det=u.x*t.y-u.y*t.x;if(fabsf(det)<.000001f)continue;
 int x0=max(0,(int)ceilf(min({p.x,q.x,r.x}))),x1=min(w-1,(int)max({p.x,q.x,r.x})),y0=max(0,(int)ceilf(min({p.y,q.y,r.y}))),y1=min(h-1,(int)max({p.y,q.y,r.y}));
 for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
 float s=((x-p.x)*t.y-(y-p.y)*t.x)/det,k=((y-p.y)*u.x-(x-p.x)*u.y)/det;
 if(s<0||k<0||s+k>1.00001f)continue;
 float zz=p.z+u.z*s+t.z*k;int o=y*w+x;if(zz>depth[o])continue;depth[o]=zz;
 V N=(ns[a]*(1-s-k)+ns[b]*s+ns[c]*k).norm();
 float a1=max(0.f,key.dot(N)*.77f+.23f),a2=max(0.f,rim.dot(N)),a3=max(0.f,fill.dot(N)),a4=powf(max(0.f,half.dot(N)),24.f);
 float d=145*a1+32*a3+37*a4,b2=117*a2*a2+20*powf(max(0.f,1-fabsf(N.x)),4);
 float ambient=.75f+.25f*min(1.f,max(0.f,(cy-y)/scale)*13);
 V col=(V{58,76,99}+V{1.13f,1.04f,.92f}*d+V{.5f,.94f,1.12f}*b2)*ambient;
 auto out=im+3*o;out[0]=min(255.f,col.x);out[1]=min(255.f,col.y);out[2]=min(255.f,col.z);
 }
 }
}
