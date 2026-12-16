// Accelerated translation of bins_common._navigation and _orientation.
// The numerical equivalence test runs before flight processing.
#include <cmath>
#include <algorithm>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using namespace std;
struct Vec {
    double x,y,z;
    Vec operator+(Vec b)const{return {x+b.x,y+b.y,z+b.z};}
    Vec operator-(Vec b)const{return {x-b.x,y-b.y,z-b.z};}
    Vec cross(Vec b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double dot(Vec b)const{return x*b.x+y*b.y+z*b.z;}
};
Vec read3(const double* v){return {v[0],v[1],v[2]};}
void matrix(double* q,double* c){
    double w=q[0],x=q[1],y=q[2],z=q[3];
    c[0]=1-2*(y*y+z*z); c[1]=2*(x*y-z*w); c[2]=2*(x*z+y*w);
    c[3]=2*(x*y+z*w); c[4]=1-2*(x*x+z*z); c[5]=2*(y*z-x*w);
    c[6]=2*(x*z-y*w); c[7]=2*(y*z+x*w); c[8]=1-2*(x*x+y*y);
}
API void advance(int count,double* nav,double* q,const double* inputs,double* out){
    constexpr double dt=.001,ue=7292115.e-11,A=6378245.,B=6356856.,e=1-B*B/(A*A);
    double C[9];matrix(q,C);
    for(int i=1;i<=count;i++,inputs+=6){
        double lat=nav[4],h=nav[3],s=sin(lat),c=cos(lat);
        double chi=sqrt(1-e*s*s),r1=A/chi+h,r2=A*(1-e)/(chi*chi*chi)+h;
        double den=sqrt(1-(2*e-e*e)*s*s),sm=e*s*c/den,cm=(1-e*s*s)/den;
        double fe=lat-asin(sm),sf=sin(fe),ye=(A*(1-e)/chi+h)*s;
        double r2sq=(r1*c)*(r1*c)+ye*ye;
        double gr=-39861679.e7/r2sq-1.5*175519.e20/(r2sq*r2sq)*(3*sf*sf-1);
        double gf=-1.5*175519.e20/(r2sq*r2sq)*sin(2*fe);
        Vec g={-gr*sm+gf*cm,gr*cm+gf*sm,0};
        Vec v=read3(nav),earth={ue*c,ue*s,0},radius={-r1*e*s*c,r1*(1-e*s*s),0};
        Vec tr={v.z/r1,v.z*tan(lat)/r1,-v.x/r2},rot=earth+tr;
        Vec f=read3(inputs+3);
        Vec accel={read3(C).dot(f),read3(C+3).dot(f),read3(C+6).dot(f)};
        Vec dv=accel-earth.cross(earth.cross(radius))-(earth+earth).cross(v)-tr.cross(v)+g;
        nav[0]+=dt*dv.x;nav[1]+=dt*dv.y;nav[2]+=dt*dv.z;
        nav[3]+=dt*v.y;nav[4]+=dt*v.x/r2;nav[5]+=dt*v.z/(r1*c);
        Vec corr={C[0]*rot.x+C[3]*rot.y+C[6]*rot.z,C[1]*rot.x+C[4]*rot.y+C[7]*rot.z,C[2]*rot.x+C[5]*rot.y+C[8]*rot.z};
        Vec w=read3(inputs)-corr,u=read3(q+1);
        double k=1-(q[0]*q[0]+u.dot(u)),qw=q[0];
        Vec b=u.cross(w);
        q[0]+=.5*dt*(-u.dot(w)+qw*k);
        q[1]+=.5*dt*(qw*w.x+b.x+u.x*k);
        q[2]+=.5*dt*(qw*w.y+b.y+u.y*k);
        q[3]+=.5*dt*(qw*w.z+b.z+u.z*k);
        matrix(q,C);
        if(i%100==0){copy(nav,nav+6,out);copy(C,C+9,out+6);out+=15;}
    }
}
API void drift(int count,double* state,double rho,double* e){
    for(int i=0;i<count;i++)for(int j=0;j<6;j++,e++){state[j]=rho*state[j]+*e;*e=state[j];}
}
