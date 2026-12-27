"""Như q4k.py nhưng mọi phép tính tìm bước đều làm tròn về số thực 32 bit như ggml. Dùng: q4k_f32.py GỐC.bf16 KHỐI_GGML"""
import sys,struct,math; sys.dont_write_bytecode=True; sys.path.insert(0,__file__.rsplit('/',1)[0]); import q4k
f=lambda v: struct.unpack('<f',struct.pack('<f',v))[0]
def tim(x,w,buoc=20):
    r=lambda v:f(f(v)+12582912.0)-12582912.0
    w=[f(a) for a in w]; mn=mx=x[0]; sw=w[0]; sx=f(sw*x[0])
    for a,c in zip(x[1:],w[1:]): mn=min(mn,a); mx=max(mx,a); sw=f(sw+c); sx=f(sx+f(c*a))
    mn=min(mn,0)
    if mx==mn: return 0.0,-mn
    q_=lambda s:[int(max(0,min(15,r(f(s*f(a-mn)))))) for a in x]
    def loi(d,m,q):
        e=0.0
        for a,c,k in zip(x,w,q): t=f(f(f(d*k)+m)-a); e=f(e+f(c*f(t*t)))
        return e
    s=f(15/f(mx-mn)); sc=f(1/s); b=loi(sc,mn,q_(s)); bm=mn
    for i in range(21):
        s=f(f(f(-1.0+f(f(0.1)*i))+15)/f(mx-mn)); q=q_(s); l=l2=xl=0.0
        for a,c,k in zip(x,w,q): l=f(l+f(c*k)); l2=f(l2+f(f(c*k)*k)); xl=f(xl+f(f(c*k)*a))
        D=f(f(sw*l2)-f(l*l))
        if D>0:
            d=f(f(f(sw*xl)-f(sx*l))/D); m=f(f(f(l2*sx)-f(l*xl))/D)
            if m>0: m=0.0; d=f(xl/l2)
            e=loi(d,m,q)
            if e<b: b,sc,mn=e,d,m
    return sc,-mn
q4k.tim_buoc=tim; g=open(sys.argv[1],'rb').read(512*200); lc=open(sys.argv[2],'rb').read(); n=0
for i in range(200):
    x=[struct.unpack("<f",b"\0\0"+g[512*i+2*k:512*i+2*k+2])[0] for k in range(256)]; n+=q4k.nen(x)==lc[144*i:144*i+144]
print('float32:',n,'/200')
