import struct,sys,json
# Minimal GGUF v3 header reader: KV pairs then tensor infos. Prints name, dims, ggml type.
T={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',27:'I64',28:'F64',29:'IQ1_M',30:'BF16'}
BPW={'F32':32,'F16':16,'BF16':16,'Q8_0':8.5,'Q6_K':6.5625,'Q5_K':5.5,'Q4_K':4.5,'Q3_K':3.4375,'Q2_K':2.625,'IQ4_NL':4.5,'IQ4_XS':4.25,'Q5_0':5.5,'Q4_0':4.5,'IQ3_S':3.4375,'IQ3_XXS':3.0625,'IQ2_XXS':2.0625,'IQ2_XS':2.3125,'IQ2_S':2.5,'Q5_1':6,'Q4_1':5,'I32':32}
d=open(sys.argv[1],'rb').read(); o=0
def u(f):
    global o; v=struct.unpack_from(f,d,o); o+=struct.calcsize(f); return v[0]
def s():
    n=u('<Q'); global o; v=d[o:o+n].decode('utf8','replace'); o+=n; return v
def val(t):
    if t in (0,1): return u('<b' if t==1 else '<B')
    if t in (2,3): return u('<h' if t==3 else '<H')
    if t in (4,5): return u('<i' if t==5 else '<I')
    if t==6: return u('<f')
    if t==7: return u('<?')
    if t==8: return s()
    if t==9:
        at=u('<I'); n=u('<Q'); return [val(at) for _ in range(n)] if n<64 else (('arr',at,n), [val(at) for _ in range(n)])[0]
    if t in (10,11): return u('<Q' if t==10 else '<q')
    if t==12: return u('<d')
assert d[:4]==b'GGUF'; o=4; ver=u('<I'); nt=u('<Q'); nkv=u('<Q')
kv={}
for _ in range(nkv):
    k=s(); t=u('<I'); kv[k]=val(t)
out=[]
for _ in range(nt):
    n=s(); nd=u('<I'); dims=[u('<Q') for _ in range(nd)]; t=u('<I'); off=u('<Q')
    out.append((n,dims,T.get(t,str(t))))
keep={k:v for k,v in kv.items() if not isinstance(v,(list,tuple)) and 'token' not in k and 'chat_template' not in k}
print(json.dumps({'kv':keep,'tensors':out}))
