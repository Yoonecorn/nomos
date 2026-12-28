"""Native GPU operations for the shared NOMOS equations.

Only numerical operands live here. Tensor views retain their device storage,
so a slice, transpose or broadcast is independent of the lifetime of its parent.
"""
from __future__ import annotations

import builtins
import ctypes as ct
import math
from types import SimpleNamespace

import numpy as np

from . import _numpy as host
from ._driver import Device, P, D, I, L, device as _device

float32, float64 = host.float32, host.float64
int8, int32, int64 = host.int8, host.int32, host.int64
bool, uint8, long = host.bool, np.dtype('uint8'), int64
native = True
inf, finfo = np.inf, np.finfo
_kinds = {dt:i for i,dt in enumerate([float64, float32, int64, int32, int8, uint8, bool])}
_ops = {k:i for i,k in enumerate((
    'copy negate not abs sign finite square sqrt rsqrt log log1p exp expm1 erfinv '
    'atanh log_cdf sigmoid softplus add subtract multiply divide power less greater le ge '
    'equal ne and or minimum maximum hypot where clamp add_scaled signbit signed_sqrt signed_log1p').split())}
_reductions = {k:i for i,k in enumerate('sum mean lo hi any all l2'.split())}


class _View(ct.Structure):
    _fields_ = [('ptr',P), ('batch',L), ('row',L), ('col',L), ('kind',I), ('literal',D)]


class _Axis(ct.Structure):
    _fields_ = [('index',_View), ('stride',L), ('size',L)]


class _Matrix(ct.Structure):
    _fields_ = [('ptr',P), ('row',L), ('col',L), ('batch',L)]


def _shape(value):
    if isinstance(value, (int, np.integer)):
        return (int(value),)
    return tuple(map(int,value))


def _strides(shape):
    out = []
    stride = 1
    for size in reversed(shape):
        out.append(stride)
        stride *= size
    return tuple(reversed(out))


def _operand(x):
    if not isinstance(x, Tensor):
        return _View(None, 0, 0, 0, 0, float(x))
    return x._view()


def _dims(shape):
    return (1,)*(3-len(shape)) + shape


def _threads(size):
    return ((int(size)+255)//256,1,1)


def _normalize(ds):
    if isinstance(ds, Device):
        return ds
    if ds is host.CPU or ds == 'cpu':
        return host.CPU
    if ds == 'cuda':
        return _device()
    if isinstance(ds,str) and ds.startswith('cuda:') and ds[5:].isdigit():
        return _device(int(ds[5:]))
    raise ValueError(f'Unsupported device {ds!r}')


device = _normalize


def _float(dt):
    return dt == float32 or dt == float64


def _joint(*args):
    dtypes = [x.dtype for x in args if isinstance(x, Tensor)]
    for kind in (float64,float32):
        if kind in dtypes:
            return kind
    if any(isinstance(x,(float,np.floating)) for x in args):
        return float32
    return np.result_type(*dtypes) if dtypes else np.result_type(*args)


def _apply(name, *args, out=None, dtype=None):
    inputs = [v for v in args if isinstance(v,Tensor)]
    dev = inputs[0].device if inputs else out.device
    if any(x.device is not dev for x in inputs) or (out is not None and out.device is not dev):
        raise ValueError('operation spans multiple devices')
    if out is None:
        shape = inputs[0].shape
        if any(x.shape != shape for x in inputs):
            shape = np.broadcast_shapes(*(x.shape for x in inputs))
        out = empty(shape,dtype=_joint(*args) if dtype is None else dtype,device=dev)
    elif any(x.shape!=out.shape and np.broadcast_shapes(x.shape,out.shape)!=out.shape for x in inputs):
        raise ValueError('output is not broadcast-compatible')
    _,m,n=_dims(out.shape)
    a,b,c = (*args, *((0,)*(3-len(args))))
    dev.launch('apply',_threads(out.size),(256,1,1),out._view(),_operand(a),_operand(b),_operand(c),
               I(_ops[name]),L(out.size),L(m),L(n))
    return out


def _unary(name, dtype=None):
    def op(value):
        return _apply(name,value,dtype=dtype)
    return op


def _binary(name, *, rev=False, dtype=None, inplace=False):
    def op(x,y):
        left,right = (y,x) if rev else (x,y)
        dt = dtype
        if name == 'divide' and not _float(_joint(x,y)):
            dt = float32
        return _apply(name,left,right,out=x if inplace else None,dtype=dt)
    return op


class Tensor:
    __slots__ = ('storage', 'address', 'shape', 'strides', 'dtype', 'size', 'ndim')
    native = True
    __array_priority__ = 2000

    def __init__(self, storage, address, shape, strides, dtype):
        self.storage, self.address = storage, address
        self.shape, self.strides = shape, strides
        self.dtype = dtype
        self.size, self.ndim = math.prod(shape), len(shape)
        if self.ndim>3 or len(strides)!=self.ndim:
            raise ValueError('Expected an array of rank at most three')

    @property
    def device(self):
        return self.storage.device

    def _view(self):
        strides = tuple(0 if n==1 else s for n,s in zip(self.shape,self.strides))
        return _View(self.address,*((0,)*(3-self.ndim)+strides),_kinds[self.dtype],0.)

    def _as(self, shape, strides, offset=0):
        address = self.address + offset*self.dtype.itemsize if self.address else None
        return Tensor(self.storage,address,tuple(shape),tuple(strides),self.dtype)

    def __len__(self):
        return self.shape[0]

    def numel(self):
        return self.size

    def item(self):
        if self.size!=1:
            raise ValueError('Expected a scalar')
        return self.cpu().item()

    def __bool__(self):
        return builtins.bool(self.item())

    def __int__(self):
        return int(self.item())

    def __float__(self):
        return float(self.item())

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def cpu(self):
        x = self.contiguous()
        dest = np.empty(self.shape,dtype=self.dtype)
        self.device.download(dest,x.address)
        self.device.check_indices()
        return host._array(dest)

    def to(self, dtype=None, *, device=None):
        if isinstance(dtype,(Device,str)) or dtype is host.CPU:
            device,dtype = dtype,None
        dest = self.device if device is None else _normalize(device)
        if dest is host.CPU:
            return self.cpu().to(dtype)
        if dest is not self.device:
            raise ValueError('Direct cross-device copies are not supported')
        return self if dtype is None or self.dtype==dtype else _apply('copy',self,dtype=dtype)

    def float(self):
        return self.to(float32)

    def double(self):
        return self.to(float64)

    def long(self):
        return self.to(long)

    def clone(self):
        return _apply('copy',self)

    def contiguous(self):
        if _strides(self.shape)==self.strides or self.size<=1:
            return self
        return self.clone()

    def view(self,*shape):
        if -1 in shape:
            pos=shape.index(-1)
            shape=shape[:pos]+(-self.size//math.prod(shape),)+shape[pos+1:]
        if math.prod(shape)!=self.size or any(n<0 for n in shape):
            raise ValueError('Invalid reshape')
        return self.contiguous()._as(shape,_strides(shape))

    def flatten(self):
        return self.view(-1)

    def unsqueeze(self,dim):
        if dim<0:
            dim+=self.ndim+1
        return self._as(self.shape[:dim]+(1,)+self.shape[dim:],self.strides[:dim]+(0,)+self.strides[dim:])

    def squeeze(self,dim):
        if dim<0:
            dim+=self.ndim
        if self.shape[dim]!=1:
            return self
        return self._as(self.shape[:dim]+self.shape[dim+1:],self.strides[:dim]+self.strides[dim+1:])

    def transpose(self,dim0,dim1):
        p=list(range(self.ndim))
        p[dim0],p[dim1]=p[dim1],p[dim0]
        return self._as([self.shape[i] for i in p],[self.strides[i] for i in p])

    @property
    def T(self):
        return self._as(self.shape[::-1],self.strides[::-1])

    def flip(self,dim):
        step=list(self.strides)
        offset=(self.shape[dim]-1)*step[dim]
        step[dim]*=-1
        return self._as(self.shape,step,offset)

    def expand(self,*shape):
        if len(shape) < self.ndim:
            raise ValueError('Invalid expansion')
        pad = len(shape) - self.ndim
        sh = (1,) * pad + self.shape
        st = (0,) * pad + self.strides
        target = tuple(n if s == -1 else s for n, s in zip(sh, shape))
        if np.broadcast_shapes(sh, target) != target:
            raise ValueError('Invalid expansion')
        return self._as(target, [s if a == b else 0 for s, a, b in zip(st, sh, target)])

    def expand_as(self,other):
        return self.expand(*other.shape)

    def diagonal(self):
        if self.ndim!=2:
            raise ValueError('Expected a matrix')
        return self._as((min(self.shape),),(sum(self.strides),))

    def select(self,dim,index):
        return self[(slice(None),)*(dim%self.ndim)+(index,)]

    def new_tensor(self, data):
        return as_tensor(data,dtype=self.dtype,device=self.device)

    def new_zeros(self, shape):
        return zeros(shape,dtype=self.dtype,device=self.device)

    def new_full(self, shape, value):
        return full(shape,value,dtype=self.dtype,device=self.device)

    __neg__ = _unary('negate')
    __invert__ = _unary('not',bool)
    __abs__ = abs = _unary('abs')
    sign = _unary('sign')
    signbit = _unary('signbit',bool)
    isfinite = _unary('finite',bool)
    square = _unary('square')
    sqrt = _unary('sqrt')
    rsqrt = _unary('rsqrt')
    log = _unary('log')
    log1p = _unary('log1p')
    exp = _unary('exp')
    __add__ = __radd__ = _binary('add')
    __sub__ = _binary('subtract')
    __rsub__ = _binary('subtract',rev=True)
    __mul__ = __rmul__ = _binary('multiply')
    __truediv__ = _binary('divide')
    __rtruediv__ = _binary('divide',rev=True)
    __pow__ = pow = _binary('power')
    __lt__ = _binary('less',dtype=bool)
    __le__ = _binary('le',dtype=bool)
    __gt__ = _binary('greater',dtype=bool)
    __ge__ = _binary('ge',dtype=bool)
    __eq__ = _binary('equal',dtype=bool)
    __ne__ = _binary('ne',dtype=bool)
    __and__ = __rand__ = _binary('and',dtype=bool)
    __or__ = __ror__ = _binary('or',dtype=bool)
    clamp_min = _binary('maximum')
    clamp_max = _binary('minimum')
    sub_ = _binary('subtract',inplace=True)
    mul_ = _binary('multiply',inplace=True)
    div_ = _binary('divide',inplace=True)

    def add_(self, value, *, alpha=1):
        return _apply('add_scaled',self,value,alpha,out=self)

    def copy_(self, value):
        return _apply('copy',value,out=self)

    def clamp(self,min=None,max=None):
        return _apply('clamp',self,-inf if min is None else min,inf if max is None else max)

    def clamp_(self,min,max):
        return _apply('clamp',self,min,max,out=self)

    def sqrt_(self):
        return _apply('sqrt',self,out=self)

    def atanh_(self):
        return _apply('atanh',self,out=self)

    def fill_diagonal_(self,value):
        self.diagonal().copy_(value)
        return self

    def masked_fill_(self,mask,value):
        return _apply('where',mask,value,self,out=self)

    def _selection(self, key):
        parts = key if isinstance(key, tuple) else (key,)
        keys = []
        for part in parts:
            if isinstance(part,(list,np.ndarray)):
                part = as_tensor(part,device=self.device)
            if isinstance(part,Tensor) and part.dtype==bool:
                keys.extend(where(part))
            elif part is Ellipsis:
                length = self.ndim - sum(x is not None and x is not Ellipsis for x in parts)
                keys.extend([slice(None)]*length)
            else:
                keys.append(part)
        count = sum(k is not None for k in keys)
        if count > self.ndim:
            raise IndexError('Too many indices')
        keys += [slice(None)]*(self.ndim-count)
        arrays=[k for k in keys if isinstance(k,Tensor)]
        if len(arrays)>2:
            raise IndexError('Too many array indices')
        adv = np.broadcast_shapes(*(k.shape for k in arrays)) if arrays else ()
        shape, strides, dynamic = [], [], []
        offset = dim = 0
        for key in keys:
            if key is None:
                shape.append(1)
                strides.append(0)
                continue
            n, s = self.shape[dim], self.strides[dim]
            dim += 1
            if isinstance(key,slice):
                start, stop, step = key.indices(n)
                shape.append(len(range(start,stop,step)))
                strides.append(s*step)
                offset += start*s
            elif isinstance(key,Tensor):
                if key.device is not self.device or key.dtype not in (int32,int64):
                    raise IndexError('Index arrays must be integers on this device')
                if not dynamic:
                    pos = len(shape)
                    shape += adv
                    strides += [0]*len(adv)
                dynamic.append((key,s,n))
            else:
                value=int(key)
                if value<0:
                    value+=n
                if not 0<=value<n:
                    raise IndexError('Tensor index out of bounds')
                offset+=value*s
        view = self._as(shape,strides,offset)
        axes=[]
        for key,s,n in dynamic:
            right = len(shape)-pos-len(adv)
            axes.append((key._as(key.shape+(1,)*right,key.strides+(0,)*right),s,n))
        return view,axes

    def _index(self, axes, source=None):
        if not axes:
            if source is None:
                return self
            if isinstance(source,Tensor) and source.storage is self.storage:
                if source.address==self.address and source.strides==self.strides and source.shape==self.shape:
                    return self
                source=source.clone()
            return self.copy_(source)
        dev = self.device
        if source is None:
            values = empty_like(self)
        elif isinstance(source,Tensor):
            if source.device is not dev or np.broadcast_shapes(source.shape,self.shape)!=self.shape:
                raise ValueError('Invalid scatter source')
            values = source.clone() if source.storage is self.storage else source
        else:
            values = source
        dynamic = [_Axis(index._view(),stride,size) for index,stride,size in axes]
        if len(dynamic)==1:
            dynamic.append(_Axis())
        _,m,n = _dims(self.shape)
        dev.launch('indexed',_threads(self.size),(256,1,1),self._view(),_operand(values),*dynamic,
                   L(self.size),L(m),L(n),I(source is not None),dev.error_word())
        if not getattr(dev.local, 'in_session', False):
            dev.check_indices()
        return values if source is None else self

    def __getitem__(self, key):
        target,axes = self._selection(key)
        return target._index(axes)

    def __setitem__(self, key, value):
        target,axes = self._selection(key)
        if isinstance(value,(list,np.ndarray)):
            value = as_tensor(value,device=self.device)
        target._index(axes,value)

    def _along(self,dim,indices,values=None):
        if indices.ndim!=self.ndim or indices.device is not self.device:
            raise IndexError('Invalid gather indices')
        dim%=self.ndim
        if any(n>self.shape[d] for d,n in enumerate(indices.shape) if d!=dim):
            raise IndexError('Gather exceeds its source')
        steps=list(self.strides)
        steps[dim]=0
        view=self._as(indices.shape,steps)
        return view._index([(indices,self.strides[dim],self.shape[dim])],values)

    def gather(self,dim,indices):
        return self._along(dim,indices)

    def scatter_(self,dim,indices,values):
        self._along(dim,indices,values)
        return self

    def scatter_reduce_(self,dim,index,values,*,reduce,include_self):
        if self.dtype!=float64 or dim!=0 or not include_self or self.ndim!=1 or index.shape!=values.shape:
            raise ValueError('Expected a column reduction')
        op={'amin':'lo','amax':'hi'}[reduce]
        self.device.launch('buckets',_threads(index.size),(256,1,1),self._view(),index._view(),values._view(),
                           L(index.size),L(self.size),I(_reductions[op]),self.device.error_word())
        if not getattr(self.device.local, 'in_session', False):
            self.device.check_indices()
        return self

    def nonzero(self):
        return as_tensor(np.argwhere(self.cpu().numpy()),device=self.device)

    def _fold(self, op, dim=None, keepdim=False, dtype=None, other=None):
        if dtype is None:
            dtype = bool if op in ('all','any') else long if op=='sum' and not _float(self.dtype) else self.dtype
        if dim is None or self.ndim<=1:
            x=self.flatten()
            result_shape=(1,)*self.ndim if keepdim else ()
            left=x._as((1,x.size),(0,1))
            if other is not None:
                other=other.flatten()._as(left.shape,left.strides)
        else:
            if self.ndim!=2:
                raise ValueError('Expected a vector or matrix')
            dim%=self.ndim
            left=self if dim==1 else self.T
            if other is not None and dim==0:
                other=other.T
            result_shape=list(self.shape)
            if keepdim:
                result_shape[dim]=1
            else:
                result_shape.pop(dim)
        m,n=left.shape
        if not n and op in ('lo','hi'):
            raise ValueError('Empty reduction')
        out=empty(result_shape,dtype=dtype,device=self.device)
        code=I(_reductions[op])
        if m:
            across=left.strides[0]==1 and m>1
            lanes=8 if across else 256
            block=(32,8,1) if across else (lanes,1,1)
            blocks=(m+31)//32 if across else m
            kernel='fold_cols' if across else 'fold_rows'
            full=n
            first=True
            while True:
                # A partial consumes one coalesced group at a time. Group
                # enough input that the intermediate fits in at most 1/256
                # of the input elements apart from a single ragged group.
                width=lanes*(32 if across else 8)
                parts=max(1,(n+width-1)//width)
                target=out if parts==1 else empty((parts,m) if across else (m,parts),float64,self.device)
                src=left.T if across else left
                factor=_View() if other is None or not first else (other.T if across else other)._view()
                self.device.launch(kernel,(blocks*parts,1,1),block,target._view(),src._view(),factor,
                                   code,L(n),L(full),I(parts),I(first),*((I(m),) if across else ()))
                if parts==1:
                    break
                left=target.T if across else target
                first=False
                n=parts
        return out

    def sum(self,dim=None,keepdim=False,dtype=None):
        return self._fold('sum',dim,keepdim,dtype)

    def mean(self,dim=None,keepdim=False):
        return self._fold('mean',dim,keepdim)

    def std(self,dim,unbiased,keepdim=False):
        centered=self-self.mean(dim=dim,keepdim=True)
        return (centered.square().sum(dim=dim,keepdim=keepdim)/(self.shape[dim]-int(unbiased))).sqrt()

    def min(self,dim=None,keepdim=False):
        return self._fold('lo',dim,keepdim)

    def max(self,dim=None,keepdim=False):
        return self._fold('hi',dim,keepdim)

    amin,amax=min,max

    def any(self,dim=None,keepdim=False):
        return self._fold('any',dim,keepdim)

    def all(self,dim=None,keepdim=False):
        return self._fold('all',dim,keepdim)

    def cumsum(self,dim):
        x = self[:,None] if self.ndim==1 else self if dim%2==0 else self.T
        m,n=x.shape
        out=empty_like(x)
        self.device.launch('prefix',_threads(n),(256,1,1),out._view(),x._view(),I(m),I(n))
        return out[:,0] if self.ndim==1 else out if dim%2==0 else out.T

    def sort(self,dim=-1):
        return sort(self,dim)

    def __matmul__(self,other):
        return _matmul(self,other)

    def addmm_(self,left,right):
        _matmul(left,right,self)
        return self


def empty(shape,dtype=float32,device=None):
    shape = _shape(shape)
    dtype = np.dtype(dtype)
    if dtype not in _kinds or any(x<0 for x in shape):
        raise ValueError('Invalid tensor shape or dtype')
    device = _normalize(device or host.CPU)
    if device is host.CPU:
        return host.empty(shape,dtype=dtype)
    storage = device.allocate(math.prod(shape)*dtype.itemsize)
    return Tensor(storage,storage.address,shape,_strides(shape),dtype)


def as_tensor(value,dtype=None,device=None):
    if isinstance(value,Tensor):
        return value.to(dtype,device=device)
    array = np.asarray(value,dtype=dtype)
    dev = _normalize(device or host.CPU)
    if dev is host.CPU:
        return host._array(array)
    out = empty(array.shape,array.dtype,dev)
    dev.upload(out.address,np.ascontiguousarray(array))
    return out


tensor=as_tensor


def full(shape,value,dtype=float32,device=None):
    out=empty(shape,dtype=dtype,device=device)
    if out.device is host.CPU:
        out.fill(value)
    elif value==0 and not np.signbit(value):
        out.device.zero(out.address,out.storage.nbytes)
    else:
        out.copy_(value)
    return out


def zeros(shape,dtype=float32,device=None):
    return full(shape,0,dtype,device)


def ones(shape,dtype=float32,device=None):
    return full(shape,1,dtype,device)


def _like(fn):
    def factory(x,*args,dtype=None,device=None):
        return fn(x.shape,*args,dtype=x.dtype if dtype is None else dtype,device=device or x.device)
    return factory


zeros_like,ones_like,full_like,empty_like=map(_like,(zeros,ones,full,empty))


def eye(size,dtype=float32,device=None):
    return zeros((size,size),dtype,device).fill_diagonal_(1)


def diag(x):
    if x.ndim==2:
        return x.diagonal().clone()
    out=zeros((x.size,x.size),x.dtype,x.device)
    out.diagonal().copy_(x)
    return out


def diagonal(x):
    return x.diagonal()


def arange(*args,dtype=int64,device=None):
    return as_tensor(np.arange(*args,dtype=dtype),device=device)


def linspace(start,stop,steps,dtype=float32,device=None):
    return as_tensor(host.linspace(start,stop,steps,dtype=dtype),device=device)


def logspace(start,stop,steps,dtype=float32,device=None):
    return as_tensor(np.logspace(start,stop,steps,dtype=dtype),device=device)


def where(cond,*args):
    if not isinstance(cond,Tensor):
        return host.where(cond,*args)
    if not args:
        return tuple(as_tensor(col,device=cond.device) for col in np.nonzero(cond.cpu().numpy()))
    return _apply('where',cond,*args,dtype=_joint(*args))


def cat(items,dim=0):
    first=items[0]
    if first.device is host.CPU:
        return host.cat(items,dim)
    dim%=first.ndim
    shape=list(first.shape)
    shape[dim]=sum(x.shape[dim] for x in items)
    out=empty(shape,dtype=_joint(*items),device=first.device)
    pos=0
    for t in items:
        end=pos+t.shape[dim]
        out[(slice(None),)*dim+(slice(pos,end),)]=t
        pos=end
    return out


def stack(items,dim=0):
    return cat([v.unsqueeze(dim) for v in items],dim)


def diff(x,dim,prepend):
    a=cat([prepend,x],dim)
    spaces=(slice(None),)*(dim%x.ndim)
    return a[spaces+(slice(1,None),)]-a[spaces+(slice(None,-1),)]


def unique(x):
    return as_tensor(np.unique(x.cpu().numpy()),device=x.device)


def bincount(x,minlength):
    out=zeros(minlength,int64,x.device)
    x.device.launch('buckets',_threads(x.size),(256,1,1),out._view(),x._view(),_View(),
                    L(x.size),L(out.size),I(_reductions['sum']),x.device.error_word())
    if not getattr(x.device.local, 'in_session', False):
        x.device.check_indices()
    return out


def sort(x,dim=-1):
    dev=x.device
    if dev is host.CPU:
        return SimpleNamespace(values=x.sort(dim=dim).values,indices=host.argsort(x,dim,stable=True))
    if x.ndim not in (1,2):
        raise ValueError('Expected a vector or matrix')
    a=x if dim%x.ndim==x.ndim-1 else x.T
    values,ids=empty_like(a),empty_like(a,dtype=int32)
    n=a.shape[-1]
    m=a.shape[0] if a.ndim==2 else 1
    width=256
    dev.launch('sort_tile',(m*((n+width-1)//width),1,1),(256,1,1),a._view(),values._view(),P(ids.address),I(n))
    if n>width:
        tmp,idx=empty_like(values),empty_like(ids)
        while width<n:
            dev.launch('merge_runs',_threads(a.size),(256,1,1),tmp._view(),P(idx.address),values._view(),
                       P(ids.address),L(a.size),I(n),I(width))
            values,tmp=tmp,values
            ids,idx=idx,ids
            width*=2
    if a is not x:
        values,ids=values.T,ids.T
    return SimpleNamespace(values=values,indices=ids)


def argsort(x,dim=-1,stable=False):
    return sort(x,dim).indices.long()


def argmax(x,dim):
    a=x if dim%2==1 else x.T
    m,n=a.shape
    if not n:
        raise ValueError('Empty search axis')
    out=empty(m,long,a.device)
    a.device.launch('row_argmax',_threads(m),(256,1,1),P(out.address),a._view(),I(m),I(n))
    return out


def _quantiles(x,q,dim,skip_nan):
    if q.ndim!=1 or q.device is not x.device or not ((q>=0)&(q<=1)).all():
        raise ValueError('Expected quantiles in [0,1]')
    a=x.flatten() if dim is None else x if dim%x.ndim==x.ndim-1 else x.T
    m,n=(1,a.size) if a.ndim==1 else a.shape
    dev=x.device
    out=empty((q.size,m),dtype=x.dtype,device=dev)
    if m and q.size:
        slots=2*out.size
        parts=min((n+255)//256,(2*dev.multiprocessors+slots-1)//slots)
        parts=max(1,parts,(n+(1<<30)-1)//(1<<30))
        state=empty((slots,3),long,dev)
        counts=empty((slots,parts,256),int32,dev)
        for shift in range(56,-1,-8):
            args=(I(m),L(n),I(parts),I(shift),P(state.address),P(counts.address))
            dev.launch('digit_count',(slots*parts,1,1),(256,1,1),a._view(),*args)
            dev.launch('digit_select',(slots,1,1),(256,1,1),q._view(),*args,I(skip_nan))
        dev.launch('interpolate',_threads(out.size),(256,1,1),out._view(),P(state.address),L(out.size))
    return out[:,0] if a.ndim==1 else out


def quantile(x,q,dim=None):
    return _quantiles(x,q,dim,False)


def nanquantile(x,q,dim=None):
    return _quantiles(x,q,dim,True)


class sparse_csr_tensor:
    def __init__(self,crow,col,values,*,size,dtype=None,device):
        self.shape = tuple(size)
        self.device = device
        self.values = values.to(dtype)
        self.row = crow.to(int32).contiguous()
        self.col = col.to(int32).contiguous()
        if self.row.size!=size[0]+1 or self.col.size!=values.size or values.size>np.iinfo(np.int32).max:
            raise ValueError('Invalid CSR tile')

    def _op(self,vector=None):
        m,n=self.shape
        out=zeros((m,n),self.values.dtype,self.device) if vector is None else empty(m,self.values.dtype,self.device)
        if vector is not None and (vector.ndim!=1 or vector.size!=n):
            raise ValueError('Matrix and vector sizes do not match')
        self.device.launch('csr',((m+7)//8,1,1),(256,1,1),out._view(),P(self.row.address),P(self.col.address),
                           self.values._view(),_View() if vector is None else vector._view(),
                           I(m),I(n),I(self.values.size),self.device.error_word())
        if not getattr(self.device.local, 'in_session', False):
            self.device.check_indices()
        return out

    def __matmul__(self,vector):
        if vector.device is not self.device:
            raise ValueError('CSR operands must share one device')
        return self._op(vector)

    def to_dense(self):
        return self._op()


def mv(a,v):
    return a._op(v)


sign,log,log1p,exp,expm1=map(_unary,('sign','log','log1p','exp','expm1'))
sqrt,rsqrt,erfinv,sigmoid=map(_unary,('sqrt','rsqrt','erfinv','sigmoid'))
isfinite=_unary('finite',bool)
minimum,maximum,hypot=map(_binary,('minimum','maximum','hypot'))
clamp=Tensor.clamp
special=SimpleNamespace(log_ndtr=_unary('log_cdf'))
nn=SimpleNamespace(functional=SimpleNamespace(softplus=_unary('softplus')))


def softmax(x,dim):
    ex=exp(x-x.amax(dim=dim,keepdim=True))
    return ex/ex.sum(dim=dim,keepdim=True)


def logsumexp(x,dim,keepdim=False):
    maximum=x.amax(dim=dim,keepdim=True)
    center=where(maximum.isfinite(),maximum,0.)
    result=center+exp(x-center).sum(dim=dim,keepdim=True).log()
    return result if keepdim else result.squeeze(dim)


def _descriptor(x):
    row,col=x.strides[-2:]
    batch=0 if x.ndim==2 or x.shape[0]==1 else x.strides[0]
    return _Matrix(x.address,row,col,batch)


def _matmul(a,b,out=None,alpha=1.0):
    left,right=a.ndim==1,b.ndim==1
    if out is None and a.device is b.device:
        if left and b.ndim==2 and len(a)==b.shape[0]:
            return matvec(b.T,a)
        if right and a.ndim==2 and len(b)==a.shape[1]:
            return matvec(a,b)
    if left:
        a=a.unsqueeze(0)
    if right:
        b=b.unsqueeze(1)
    if not isinstance(a,Tensor) or not isinstance(b,Tensor) or a.device is not b.device:
        raise ValueError('Expected two device operands')
    m,k=a.shape[-2:]
    if k!=b.shape[-2]:
        raise ValueError('Incompatible contraction dimensions')
    n=b.shape[-1]
    outer=np.broadcast_shapes(a.shape[:-2],b.shape[:-2])
    batch=math.prod(outer)
    dt=_joint(a,b)
    if not _float(dt):
        raise TypeError('Expected a floating-point product')
    a,b=a.to(dt),b.to(dt)
    if (alpha==1.0 and not outer and dt==float64 and a.device.capability>=80 and (
            (m>=64 and n>=32 and k>=32 and m*n>=64*32*a.device.multiprocessors)
            or (m>=16 and n>=16 and k>=16 and max(m,n,k)>=256 and m*n*k>=16_000_000))):
        if out is not None and (out.shape!=(m,n) or out.dtype!=dt or out.device is not a.device):
            raise ValueError('Incompatible accumulator')
        sym=m==n and a.address==b.address and a.strides==b.strides[::-1]
        return packed_product(a,None if sym else b.T,out=out)
    if out is None:
        c=empty(outer+(m,n),dt,a.device)
    else:
        c=out
        if c.shape!=outer+(m,n) or c.dtype!=dt or c.device is not a.device:
            raise ValueError('Incompatible accumulator')
    if m and n and batch:
        sym=m==n and a.address==b.address and a.strides==b.strides[:-2]+b.strides[-2:][::-1]
        width=64 if dt==float64 else 128
        name='dgemm' if dt==float64 else 'sgemm'
        if min(m,n)<width:
            width=16
            name+='_small'
        number=D if dt==float64 else ct.c_float
        grid=((n+width-1)//width,(m+width-1)//width,batch)
        c.device.launch(name,grid,(16,16,1),_descriptor(c),_descriptor(a),_descriptor(b),
                        I(m),I(n),I(k),number(alpha),number(out is not None),I(sym))
    if left:
        c=c.squeeze(-2)
    return c.squeeze(-1) if right else c


bmm=_matmul


def _factor(fn):
    """Use LAPACK on the host for factorizations; keep products on the device."""
    def run(*args,**kwargs):
        x=args[0]
        if x.device is host.CPU:
            return fn(*args,**kwargs)
        values=fn(*(a.cpu() if isinstance(a,Tensor) else a for a in args),**kwargs)
        if isinstance(values,tuple):
            return tuple(as_tensor(a,device=x.device) for a in values)
        return as_tensor(values,device=x.device)
    return run




def _tridiagonal(x,nt=256,multiple=2):
    from ._driver import _check,ref
    d=x.device
    n=len(x)
    if x.dtype!=float64 or x.shape!=(n,n):
        raise ValueError('Expected a square real double matrix')
    a=x.clone()
    buf=empty((4,n),dtype=float64,device=d)
    tickets=zeros((),dtype=int32,device=d)
    fn=d.function('reflect')
    limit=I()
    _check(d.lib.cuOccupancyMaxActiveBlocksPerMultiprocessor,ref(limit),fn,nt,ct.c_size_t(0))
    grid=min(d.multiprocessors*min(limit.value,multiple),(n*32+nt-1)//nt)
    if grid<=0 or grid*2*n>=1<<32:
        raise ValueError('grid unsupported')
    params=P(a.address),P(buf.address),I(n),P(tickets.address)
    argv=(P*len(params))(*(ct.addressof(v)for v in params))
    _check(d.lib.cuLaunchCooperativeKernel,fn,grid,1,1,nt,1,1,0,None,argv)
    de=buf[:2].cpu().numpy()
    return a,de[0],de[1,:-1]


def _backtransform(reflectors,z):
    from ._driver import _check,ref
    d=reflectors.device
    vec=as_tensor(z.T,device=d)
    if z.shape[1] == 0:
        return vec.T
    n=len(reflectors)
    params=P(reflectors.address),P(vec.address),I(n)
    argv=(P*len(params))(*(ct.addressof(v)for v in params))
    _check(d.lib.cuLaunchKernel,d.function('backtransform'),z.shape[1],1,1,256,1,1,n*8,None,argv,None)
    return vec.T


def _cooperative_matrix(x):
    if not isinstance(x, Tensor) or x.ndim!=2 or x.dtype!=float64:
        return False
    n=len(x)
    return (x.device.cooperative and x.device.capability>=70 and x.shape[1]==n
            and 256<=n<=4096 and n*8+256<=x.device.shared_bytes)


def _dense_eigenpairs(x,columns,extent=None):
    from scipy.linalg import eigh_tridiagonal
    vectors,diag,offdiag=_tridiagonal(x)
    if not (np.isfinite(diag).all() and np.isfinite(offdiag).all()):
        raise np.linalg.LinAlgError('Non-finite matrix in tridiagonal eigensolver')
    n=len(x)
    median=0.
    if columns>=n:
        vals,basis=eigh_tridiagonal(diag,offdiag,check_finite=False)
        if extent is not None:
            median=host._spectral_median(vals,extent)
    else:
        if extent is None:
            vals=sturm(diag,offdiag,x.device)
        else:
            # The truncated nonnegative spectrum is padded with zeros
            # if the measured dimension exceeds the matrix dimension.
            centers=[]
            if extent:
                centers=[n-1-i for i in ((extent-1)//2,extent//2) if i<n]
            orders=np.concatenate((np.arange(n-columns,n),centers)).astype(np.int32)
            res=sturm(diag,offdiag,x.device,orders)
            vals=res[:columns]
            median=float(np.maximum(res[columns:],0.).sum()*.5)
        # Inverse iteration needs disjoint irreducible blocks. For an
        # exactly split matrix LAPACK returns block assignments as well.
        basis = None
        if np.all(offdiag):
            try:
                basis = _eigenwindow(diag, offdiag, vals[-columns:])
            except np.linalg.LinAlgError:
                basis = None
        if basis is None:
            _, basis = eigh_tridiagonal(diag, offdiag, select='i',
                                        select_range=(n-columns, n-1),
                                        check_finite=False, lapack_driver='stebz')
    return vals, _backtransform(vectors,basis), median


def _eigh(x):
    if not _cooperative_matrix(x):
        return _factor(host.linalg.eigh)(x)
    vals,vec,_=_dense_eigenpairs(x,len(x))
    return as_tensor(vals,device=x.device),vec


class linalg:
    @staticmethod
    def vector_norm(x,dim=None,keepdim=False):
        return x._fold('l2',dim,keepdim) if isinstance(x,Tensor) else host.linalg.vector_norm(x,dim,keepdim)

    cholesky=staticmethod(_factor(host.linalg.cholesky))
    cholesky_ex=staticmethod(_factor(host.linalg.cholesky_ex))
    solve=staticmethod(_factor(host.linalg.solve))
    inv=staticmethod(_factor(host.linalg.inv))
    eigh=staticmethod(_eigh)
    eigvalsh=staticmethod(_factor(host.linalg.eigvalsh))
    qr=staticmethod(_factor(host.linalg.qr))
    svd=staticmethod(_factor(host.linalg.svd))


cholesky_inverse=_factor(host.cholesky_inverse)
cholesky_solve=_factor(host.cholesky_solve)


class cuda:
    @staticmethod
    def mem_get_info(device):
        return device.info()

    @staticmethod
    def empty_cache():
        from ._driver import current
        current().release()


def refine_deleted(gram,rhs,vectors,inv,diag_inv,ridge,coef):
    """Correct the constrained normal-equation residual in data space."""
    residual=rhs-gram@coef-coef*ridge[None,:]
    residual.fill_diagonal_(0.)
    y=(vectors.T@residual)*inv
    scale=(vectors.T*y).sum(0)/diag_inv
    y=y-inv*vectors.T*scale[None,:]
    return (coef+vectors@y).fill_diagonal_(0.)


def matvec(a,x):
    """Compute each dot as a bounded tree, including strided columns.

    A single output row can have millions of terms. Distribute them
    across the same tiles as weighted sums without copying the vector.
    """
    factor=x[None,:].expand_as(a)
    return a._fold('sum',dim=1,dtype=_joint(a,x),other=factor)


def refine_integral(j,p,z,h):
    m,n=z.shape if z.ndim==2 else (1,z.size)
    z.device.launch('refine_integral',_threads(z.size),(256,1,1),j._view(),p._view(),z._view(),h._view(),I(m),I(n))


def incidence_factors(log_l,valid,cols):
    log_l = log_l[:,cols].double()
    tile = cat((log_l,log_l.new_zeros((1,len(cols)))),dim=0)
    likelihood = exp(tile-tile.amax(0,keepdim=True))
    likelihood[:-1].masked_fill_(~valid[:,cols],0.)
    return likelihood


def bulk_moments(z,vals,vecs,n_top,tf):
    width = len(vals)-n_top
    y = vecs[:,:width].T @ z
    e = vals[:width]
    yt = y[:,tf].T
    return y.square().sum(0),(e[:,None]*y.square()).sum(0),yt@y,(yt*e)@y


def _packed_panel(a,b=None,*,out=None):
    digits, reuse = 8, 2
    dev=a.device
    m,k=a.shape
    sym=b is None
    n=m if sym else b.shape[0]
    if k*16384*digits>=2**31:
        raise ValueError('unsafe integer accumulator bound')
    if a.dtype!=float64 or (not sym and (b.shape[1]!=k or b.dtype!=a.dtype)):
        raise ValueError('packed_product expects two double rows of equal lengths')
    npanel=(k+31)//32
    def encode(x):
        r=x.shape[0]
        ld=(r+63)//64*64
        e=empty(r,int32,dev)
        packed=dev.allocate(digits*ld*npanel*32)
        dev.launch('exponents',((r+31)//32 if x.strides[0]==1 else r,1,1),(256,1,1),_descriptor(x),P(e.address),I(r),I(k))
        grid=((ld+127)//128,8,npanel) if x.strides[0]==1 else (ld//32,2,npanel)
        dev.launch('split8',grid,(128,1,1),
                   _descriptor(x),P(e.address),P(packed.address),I(r),I(k),I(ld))
        return e,packed,ld
    xe,xq,lda=encode(a)
    ye,yq,ldb=(xe,xq,lda) if sym else encode(b)
    value=out if out is not None else empty((m,n),float64,dev)
    height=32*reuse
    dev.launch('octets',((n+31)//32,(m+height-1)//height,1),(32,8,1),
               _descriptor(value),P(xq.address),P(yq.address),P(xe.address),P(ye.address),
               I(m),I(n),I(npanel),I(lda),I(ldb),I(sym),I(out is not None))
    return value


def packed_product(a,b=None,*,out=None):
    """Multiply double rows with exact integer dot products on tensor cores.

    Each row, scaled by 2**(5-ilogb(max_abs)), has maximum in [32, 64).
    Rounding after a left shift of 56 bits costs at most 2**-62 times the
    row maximum. Each of the eight signed bytes has magnitude <= 128,
    so for a length-k dot product the omitted convolution orders cost
    <= k * max_abs_a * max_abs_b * 16 * sum((j+1)*256**-j, j >= 8).
    Including input rounding, the coefficient on k * max_a * max_b
    is < 2**-56, before FP64 reconstruction. Each signed 32-bit
    coefficient accumulator is exact, bounded by 8 * 128**2 * k.
    """
    m,k=a.shape
    n=m if b is None else b.shape[0]
    digits=8
    tiles=((1<<31)-1)//(digits*128*128*32)
    # The packed input is reused by every adjacent output tile. Contract
    # by full groups of 32 contiguous words; bound live packing workspace.
    packed_rows=((m+63)//64)*64+(0 if b is None else ((n+63)//64)*64)
    step=32*min(tiles,max(1,(2*a.device.cache_bytes)//(digits*packed_rows*32)))
    for first in range(0,k,step):
        band=slice(first,first+step)
        out=_packed_panel(a[:,band],None if b is None else b[:,band],out=out)
    return out


class WeightedGram:
    """Solve many weighted regressions on one fixed design."""

    def __init__(self, design):
        n,k=design.shape
        self.v=design
        self.width=k*(k+1)//2
        self.rows=max(1,design.device.cache_bytes//(self.width*design.dtype.itemsize))
        self.cached=self._basis(design) if n<=self.rows else None

    def _basis(self, v):
        rows=len(v)
        p=empty((rows,self.width),v.dtype,v.device)
        v.device.launch('quadratic_basis',_threads(p.size),(256,1,1),_descriptor(p),_descriptor(v),
                        I(rows),I(self.width))
        return p

    def solve(self, weights, response, ridge):
        n,k=self.v.shape
        if self.v.dtype!=float64 or k>96 or weights.shape!=response.shape or weights.shape[1]!=n:
            raise ValueError('Invalid weighted projection operands')
        if self.cached is not None:
            a=weights@self.cached
        else:
            a=zeros((len(weights),self.width),float64,self.v.device)
            for r in range(0,n,self.rows):
                sl=slice(r,r+self.rows)
                a.addmm_(weights[:,sl],self._basis(self.v[sl]))
        b=(weights*response)@self.v
        self.v.device.launch('solve_packed',(len(weights),1,1),(256,1,1),
                             _descriptor(a),_descriptor(b),_descriptor(ridge),I(k))
        return b


def spike_eigh(matrix, columns, extent):
    if _cooperative_matrix(matrix):
        vals,vec,center=_dense_eigenpairs(matrix,columns,extent)
        return as_tensor(vals,device=matrix.device),vec,center
    values,vectors,median=host.spike_eigh(matrix.cpu(),columns,extent)
    return (as_tensor(values,device=matrix.device),as_tensor(vectors,device=matrix.device),median)


def inverse_cholesky(matrix):
    """Return L^-1, not A^-1, for A=L L.T. Failure returns a nonzero index."""
    n=len(matrix)
    if matrix.dtype!=float64 or matrix.shape!=(n,n):
        raise ValueError('Expected square double matrix')
    dev=matrix.device
    inv=zeros(matrix.shape,float64,dev)
    info=zeros((),int32,dev)
    _factor_block(matrix,inv,0,dev,info)
    return inv,info


def inverse_partial(factor,rtg,tf,shrink):
    return precision_partial(factor.T@factor,rtg,tf,shrink)


def precision_partial(precision,rtg,tf,shrink):
    """Consume a private precision matrix; do not overwrite its input data."""
    d=precision.diagonal().clamp_min(1.e-12)
    q=rtg*shrink
    b=precision@q
    unexplained=(1.-inner(b,q,dim=0)).clamp_min(1.e-6)
    del q
    for a,col,is_target in ((b,unexplained,1),(precision,d,0)):
        m,n=a.shape
        a.device.launch('partial_scale',_threads(a.size),(256,1,1),_descriptor(a),
                        d._view(),col._view(),I(m),I(n),I(is_target))
    b[:,tf]=precision
    return b,d


def positive_factor(matrix):
    inv,info = inverse_cholesky(matrix)
    if int(info.item()):
        raise np.linalg.LinAlgError('Matrix is not positive definite')
    return inv


def ridge_diagonal(r, lam):
    # diag(R^-1) = column norms squared of the inverse lower factor.
    a = (1. - lam) * r
    a.diagonal().add_(lam).add_(1.e-10)
    inv = positive_factor(a)
    return inner(inv,inv,dim=0).clamp_min(1.e-12)


def even_traces(a):
    return a.square().sum().item(), (a @ a.T).square().sum().item()


def _factor_block(a,b,offset,dev,info):
    length=len(a)
    if length<=64:
        dev.launch('inverse_cholesky_tile',(1,1,1),(256,1,1),_descriptor(b),_descriptor(a),
                   I(length),I(offset),P(info.address))
    else:
        step=64*((length+127)//128)
        left=b[:step,:step]
        right=b[step:,step:]
        _factor_block(a[:step,:step],left,offset,dev,info)
        panel=a[step:,:step]@left.T
        _factor_block(a[step:,step:]-panel@panel.T,right,offset+step,dev,info)
        b[step:,:step]=-(right@panel)@left


class LogGram:
    """Reuse the centered log-rate Gram on the device.

    For R=(I-B B.T)Y and D=B.T Y the correction is D.T (B.T B - 2I) D, without
    assuming unit column lengths. Work on Y-mean first. A final rank-two
    update restores the mean of the residual, not of the original rates.
    """
    def __init__(self,n,g,blocks):
        self.n,self.g,self.blocks=n,g,blocks
        self.gram=None

    def moments_and_gram(self, device):
        """Single-scan shifted-mean moments (s1, s2_centered) and centered Gram (0 catastrophic cancellation!)."""
        self.device = device
        self.gram = zeros((self.g, self.g), float64, device)
        mu0 = None
        s1 = zeros(self.g, float64, device)
        s2 = zeros(self.g, float64, device)
        for _, x in self.blocks():
            if mu0 is None:
                mu0 = x.mean(dim=0)
            xc = x - mu0
            s1.add_(xc.sum(dim=0))
            s2.add_(inner(xc, xc, dim=0))
            self.gram.addmm_(xc.T, xc)
            del xc
        if mu0 is None:
            mu0 = zeros(self.g, float64, device)
        delta = s1 / float(max(self.n, 1))
        self.mu = mu0 + delta
        var = (s2 / float(max(self.n, 1)) - delta.square()).clamp_min(0.0)
        self.gram.addmm_((-float(self.n)) * delta[:, None], delta[None, :])
        return self.mu, var

    def standardize(self,mu,inv_std):
        self.mu,self.inv,self.device=mu,inv_std,mu.device
        if self.gram is None:
            self.gram=zeros((self.g,self.g),float64,self.device)
            for _,x in self.blocks():
                centered=x-self.mu
                self.gram.addmm_(centered.T,centered)

    def cross(self,left,right):
        return self.gram[left[:,None],right[None,:]]*self.inv[left,None]*self.inv[None,right]

    def apply_gram(self,columns,vectors,output=None):
        v=zeros((self.g,vectors.shape[1]),float64,self.device)
        v[columns]=vectors*self.inv[columns,None]
        if output is not None:
            for rows,x in self.blocks():
                output[rows]=(x-self.mu)@v
        return (self.gram@v)[columns]*self.inv[columns,None]

    def _remove(self,basis,coeff):
        k=(basis.T@basis).to(self.device)-2.*eye(basis.shape[1],float64,self.device)
        self.gram.addmm_(coeff.T,k@coeff)

    def residualize(self,blocks,hermite):
        self.rem=zeros(self.n,float64,self.device)
        self.back=zeros(self.g,float64,self.device)
        for rows,basis,moments in blocks:
            sums=basis.sum(0)
            self._remove(basis,moments[1]-sums[:,None]*self.mu)
            self.rem[rows]=1.-basis@sums
        if hermite is not None:
            self._remove(hermite[0],hermite[3])

    def adjust(self,i,x):
        self.back+=self.rem[i:i+len(x)]@x

    def flush(self):
        t=self.back-0.5*(self.rem@self.rem)*self.mu
        value,self.gram=self.gram,None
        value.addmm_(stack((t,self.mu),dim=1),stack((self.mu,t)))
        return value


def signed_sqrt(x):
    return _apply('signed_sqrt',x)


def signed_log1p(x,scale):
    return _apply('signed_log1p',x,scale)


def add_product(out, left, right, alpha=-1.0):
    if alpha == 1.0:
        return _matmul(left, right, out=out, alpha=1.0)
    m, k = left.shape
    n = right.shape[1]
    if (out.dtype == float64 and out.device.capability >= 80
            and m >= 16 and n >= 16 and k >= 16 and max(m, n) >= 256 and m * n * k >= 16_000_000):
        # For large-k projections, INT8 Tensor Core packed_product + fused sub_ is faster than 1/64-FP64 dgemm.
        return out.add_(_matmul(left, right), alpha=alpha)
    return _matmul(left, right, out=out, alpha=alpha)


def rate_views(blk, denom, c_link, max_val, w_ref=None, need_ms=True, need_oc=True):
    dev = blk.device
    n, g = blk.shape
    rt = empty((n, g), float64, dev)
    sq = empty((n, g), float64, dev)
    lg = empty((n, g), float64, dev)
    ms = empty((n, g), float64, dev) if need_ms else None
    oc = empty((n, g), float64, dev) if need_oc else None
    use_link = int(float(c_link) > 0.0 and float(max_val) > 0.0)
    base = math.expm1(float(c_link)) if use_link else 1.0
    use_w = int(w_ref is not None)
    null_v = _View(0, 0, 0, 0, 0)
    dev.launch(
        'rate_views', _threads(n * g), (256, 1, 1),
        rt._view(), sq._view(), lg._view(),
        ms._view() if ms is not None else null_v,
        oc._view() if oc is not None else null_v,
        blk._view(), denom._view(),
        w_ref._view() if w_ref is not None else null_v,
        L(n), L(g), D(float(max_val)), D(float(c_link)), D(base), I(use_link), I(use_w),
    )
    return rt, sq, lg, ms, oc


def sturm(d,e,dev,orders=None):
    size=len(d)
    if orders is None:
        orders=np.arange(size,dtype=np.int32)
    count=len(orders)
    scale=max(float(abs(d).max()),float(abs(e).max(initial=0.)))
    if scale==0.:
        return np.zeros(count)
    x,y=d/scale,e/scale
    radius=np.zeros(size)
    radius[1:]=abs(y)
    radius[:-1]+=abs(y)
    margin=np.finfo(float).eps*np.maximum(abs(x)+radius,1.)
    lower=float((x-radius-margin).min())
    upper=float((x+radius+margin).max())
    ondev=as_tensor(np.concatenate([x,y*y]),device=dev)
    result=empty(count,float64,dev)
    ranks=as_tensor(np.asarray(orders,dtype=np.int32),device=dev)
    dev.launch('spectrum',(count,1,1),(32,1,1),P(ondev.address),P(ondev.address+8*size),
               P(result.address),P(ranks.address),I(size),D(lower),D(upper))
    return result.cpu().numpy()*scale


def inverse_iteration(d,e,w):
    from scipy.linalg.lapack import dstein
    n=len(d)
    block=np.ones(n,dtype=np.int32)
    split=np.zeros(n,dtype=np.int32);split[0]=n
    vec,info=dstein(d,e,w,block,split)
    return vec,info


def _eigenwindow(d,e,w):
    """Inverse iteration on a single irreducible tridiagonal."""
    scale=max(abs(d).max(),abs(e).max())
    vec,info=inverse_iteration(d/scale,e/scale,w/scale)
    if info or not np.isfinite(vec).all():
        raise np.linalg.LinAlgError('inverse iteration did not converge')
    return vec


def normalize_rms(data, mask, *, inplace):
    """Compute the RMS from masked squares rather than extracting indices."""
    out = data if inplace else data.clone()
    out.masked_fill_(~mask, 0.)
    count = mask.sum().clamp_min(1).double()
    scale = sqrt(out.double().square().sum() / count).clamp_min(1.e-12)
    return out.div_(scale)


def gcv_grid(s2, alphas, power, perp, n_obs):
    a, s = alphas[:, None], s2[None, :]
    rss = (a / (s + a)).square() @ power + perp
    df = (s / (s + a)).sum(dim=1, keepdim=True)
    gap = (1. - df / max(n_obs, 1.)).clamp_min(1.e-3)
    return where(df >= n_obs - 1.e-3, 1.e30, rss / gap.square())


def gcv_regulator_grid(s2, alphas, vecs, v2, vtb, n_obs):
    """Same LOO residual expansion as the host, one product per term."""
    a, s = alphas[:, None], s2[None, :]
    q = 1. / (s + a + 1.e-12)
    pp = (q @ v2.T).clamp_min(1.e-12)
    qq = q.square() @ v2.T
    cross = vecs.T * vtb
    scale = (q @ cross) / pp
    sinv = where(s > 1.e-10 * s[0, -1].clamp_min(1.e-30), 1. / s.clamp_min(1.e-30), 0.)
    h = s * q
    delta = h - 1.
    rss = (sinv * delta.square()) @ vtb.square()
    rss.sub_((2. * scale) * ((sinv * delta * h) @ cross))
    rss.add_(scale.square() * ((sinv * h.square()) @ v2.T))
    df = (s.size - 1) - a * (q.sum(dim=1, keepdim=True) - qq / pp)
    gap = 1. - df / max(n_obs, 1.)
    return where(gap <= 1.e-4, 1.e30, rss / gap.clamp_min(1.e-3).square())


def normalize_symmetric(gram, factors):
    n = len(gram)
    gram.device.launch('normalize_symmetric',((n+15)//16, (n+15)//16, 1), (16,16,1),
                       _descriptor(gram), factors._view(), I(n))
    return gram


def subtract_low_rank(g, u, weights):
    correction = (u.T * weights[None, :]) @ u
    return _apply('subtract',g,correction,out=correction)


def normal_scores(x):
    """Column-specific tie ranks without rank or permutation matrices."""
    n,g=x.shape
    dev=x.device
    if not n or not g:
        return empty_like(x,dtype=float64)
    span=1 << (n-1).bit_length()
    scratch=span*(float64.itemsize+int32.itemsize)
    if scratch > dev.shared_bytes:
        # A complete column does not fit. Use the identical tiled host sort
        # over the full observation dimension, never a truncated ranking.
        out=empty_like(x,dtype=float64)
        width=host.tile_rows(n)
        for j in range(0,g,width):
            panel=slice(j,j+width)
            values=host.normal_scores(x[:,panel].cpu())
            out[:,panel]=as_tensor(values,device=dev)
        return out
    table=as_tensor(host._normal_score_table(n),device=dev)
    out=empty_like(x,dtype=float64)
    dev.launch('rank_columns',(g,1,1),(min(span,256),1,1),out._view(),x._view(),
               P(table.address),I(n),I(span),shared=scratch)
    return out


def profile_likelihood(log_x, log_zero, profile, active, grid):
    """All Box-Cox likelihoods at the original power coordinates."""
    dev=log_x.device
    n,g=log_x.shape
    scratch=n*float64.itemsize
    if scratch+32*float64.itemsize>dev.shared_bytes:
        values=host.profile_likelihood(*(x.cpu() for x in (log_x,log_zero,profile,active,grid)))
        return as_tensor(values,device=dev)
    ll=zeros((len(grid),g),dtype=float64,device=dev)
    work=log_x.T.contiguous()
    sign=profile.T.sign().to(int8)
    dev.launch('profile_grid',(g,len(grid),1),(256,1,1),ll._view(),work._view(),
               log_zero._view(),sign._view(),active._view(),grid._view(),I(n),shared=scratch)
    return ll


def apply_exposure(x,c,maximum):
    out=empty_like(x)
    x.device.launch('exposure',_threads(x.size),(256,1,1),out._view(),x._view(),
                    L(x.shape[-1]),L(x.size),D(maximum),D(c),D(math.expm1(c)))
    return out


def inner(x,y,dim=None):
    if x.device is not y.device or x.shape!=y.shape:
        raise ValueError('Expected operands of identical shape and device')
    return x._fold('sum',dim=dim,dtype=float64,other=y)


def dispersion(rates, root, unit, groups, offsets, depth, means, diagonal):
    """Column moments after the fixed nuisance projection, in one pass."""
    n,g=rates.shape
    parts=max(1,(n+255)//256)
    buf=empty((3,parts,g),float64,rates.device)
    inputs=(rates,root,unit,groups,offsets,depth,means,diagonal)
    rates.device.launch('dispersion',(((g+31)//32)*parts,1,1),(32,8,1),
                        P(buf.address),*(x._view() for x in inputs),I(n),I(g),I(parts))
    s,q,d=(buf[j].sum(0) for j in range(3))
    return s+q,d
