+++
title = 'CuTe学习7-SM90 TMA and mbarrier'
date = '2026-08-11T16:17:16+08:00'
draft = false
description = '基于CuTe封装讲解SM90 TMA and mbarrier'
readingTimeText = '阅读此文大概需要好几分钟'
tags = ['CuTe','TMA','mbarrier']
categories = ['Technical Blog']
+++

# TMA 

{{< image src="TMA.png" alt="TMA">}}

*Source from [ServeTheHome](https://www.servethehome.com/nvidia-h100-hopper-details-at-hc34-as-it-waits-for-next-gen-cpus/nvidia-h100-async-memory-copy-using-tma/)*

TMA（Tensor Memory Accelerator）是Hopper架构中引入的异步内存搬运专用硬件。具体来讲，TMA完全接手了本该由线程处理的地址计算和越界检查，同时可以执行硬件级别的swizzle。TMA还支持cluster内multicast，cluster内SM单元shared memory通信这类cluster内通信特性。TMA还引入了硬件级别的同步原语mbarrier，可以提供更细粒度的同步机制。接下来笔者将结合CuTe封装讲解TMA的特性和用法。

## CUtensorMap
{{< image src="TMAdesc.png" alt="TMAdesc" maxWidth="500px">}}

TMA依赖于host中创建的descriptor来计算目标内存的地址，该描述符在cuda中被封装为128字节(byte)的结构体，该结构体在硬件层面编码了描述一个张量及其切片模式所需要的所有元数据，目前nvidia仍未公布该结构体内具体成员。我们在host通过cuda api创建CUtensorMap。

```CPP
CUtensorMap tma_desc;
uint64_t globalDim[2] = {1024, 2048};       // 全局矩阵尺寸 1024x2048
uint64_t globalStrides[1] = {2048 * sizeof(half)}; // 跨度
uint32_t boxDim[2] = {64, 128};            // 每次 TMA 搬运 64x128 的 Tile

cuTensorMapEncodeTiled(
    &tma_desc,                      // 输出的描述符指针
    CU_TENSOR_MAP_DATA_TYPE_FLOAT16,// 数据类型
    2,                              // 维度数 (2D)
    globalAddr,                     // Global Memory 指针
    globalDim, globalStrides,
    boxDim,
    elementStrides,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,     // 写入 Shared Memory 时的自动 Swizzle 模式
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
);
```
然后我们将desc按值传递给device函数，就可以在核函数中调用
```CPP
cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes
"r"(dst_addr), "l"(desc_addr), "r"(coord_x), "r"(coord_y), "r"(mbar_addr)
```
来触发TMA。

## CuTe TMA
TMA tensor 当然也是tensor，但是当我们试图打印这个Tensor的时候，我们会发现输出和之前的tensor都不一样。
``` CPP
Tensor mA = tma_a.get_tma_tensor(make_shape(M,K));
if (thread(0)) {print(mA);}
```
``` CPP
mA: ArithTuple(_0,_0) o (1024,1024):(_1@1,_1@0)
```
ArithTuple是什么，这个带@的stride又是什么呢。

### TMA operand
```CPP
cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes
"r"(dst_addr), "l"(desc_addr), "r"(coord_x), "r"(coord_y), "r"(mbar_addr)
```
仔细观察这条2D PTX指令的操作数，我们发现操作数并不是直接的目标内存地址，而是"l"(desc_addr), "r"(coord_x), "r"(coord_y)，TMA描述符的地址和TMA的坐标(TMA coordinates)。而普通的CuTe Tensor储存GMEM的指针，接收坐标计算得出偏移过的内存地址，这种Tensor是无法应用于TMA的，因为我们不需要内存地址，我们只需要TMA的坐标。

### Implicit CuTe Tensors

之前我们介绍Tensor的时候，强调Tensor是Layout + Iterator，这里的iterator类型非常灵活，传统Tensor中我们可以传入GMEM pointer，传入一个栈分配内存的pointer等等。其实上这个iterator可以连pointer都不是，可以是任何随机访问迭代器。

比如说 cute::counting_iterator，这个迭代器储存了起始数和步长，可以用于表示一个数列。
```CPP
Tensor A = make_tensor(counting_iterator<int>(42), make_shape(4,5));
print_tensor(A);
```
``` CPP
counting_iter(42) o (4,5):(_1,4):
   42   46   50   54   58
   43   47   51   55   59
   44   48   52   56   60
   45   49   53   57   61
```
这当然也是一个CuTe Tensor，我们可以对其应用任何合法的Tensor操作（e.g. Tiling）。有了Iterator上的自由，接下来我们创造一种迭代器以构建TMA Tensor。

### ArithTupleIterators and ArithTuples

CuTe创造了`ArithmeticTupleIterator`类迭代器来存储TMA坐标和定义了基于TMA坐标的运算。它可以：
- dereference 到一个TMA坐标
- offset另一个TMA坐标
我们看一个例子
```CPP
ArithmeticTupleIterator citer_1 = make_inttuple_iter(42, Int<2>{}, Int<7>{});
ArithmeticTupleIterator citer_2 = citer_1 + make_tuple(Int<0>{}, 5, Int<2>{});//offset
print(*citer_2);//dereference(42,7,_9)
```
ArithTuplesIterators储存了一个ArithTuples，cute::Tuple是不可加的，ArithTuples重载了`operator+`，实现了TMA坐标的运算。
如此，我们就可以进行TMA坐标的运算。作者更愿意将其比较为n维向量，ArithTuples的每个元素都是正交的，其运算性质和向量一模一样。
ArithTuple定义在*cute/numeric/arithmetic_tuple.hpp*中。在代码中使用别名E<{}>创建。这里我们只列举几个简单的表达，当然，ArithTuple也可以嵌套。
| C++ object | Description | String representation |
| --- | --- | --- |
| `E<{}>` | 1 | 1 |
| `E<0>{}` | (1,0,...) | 1@0 |
| `E<1>{}` | (0,1,0,...) | 1@1 |
| `E<0,0>{}` | ((1,0,...),0,...) | 1@0@0 |
| `E<0,1>{}` | ((0,1,0,...),0,...) | 1@1@0 |
| `E<1,0>{}` | (0,(1,0,...),0,...) | 1@0@1 |
| `E<1,1>{}` | (0,(0,1,0,...),0,...) | 1@1@1 |

这里@表示在某个位置，比如1@0就表示 1 在第0个位置，所以我们得到(1,0,...)。值得注意的是，这里使用...表示与任意ArithTuple的可加性，比如1@0要和1@2^10仍然保持可加。ArithTuple保存数据的方式类似于压缩稀疏矩阵，只记录非0元素，这样任意ArithTuple便可以看作是一个无限维的向量，自然和所有向量都可加。

### Non-integer Offsets
现在我们解决了TMA坐标运算的问题，但是我们还没有解决如何得到TMA坐标offset的问题。普通的layout会把逻辑坐标(i,j)映射为1-D offset，很显然我们并不需要如此的offset，我们希望可以把逻辑坐标(i,j)映射为TMA坐标。同样的，CuTe stride也不必须是整数，我们可以使用前面定义的ArithmeticTuple作为stride，这样逻辑坐标(i,j)就可以映射为TMA坐标。CuTe重载了`operator*`以实现标量和ArithmeticTuple运算。比如说，5\*E<1>{}简写作5@1，表示(0,5,0,...)。

如果我们的stride是(1,100)，和(i,j)做内积会得到i + 100j，这是一个线性offset。我们使用ArithmeticTuple作为stride(1@1,1@0)，(i,j)就会被映射到i@1 + j@0 = (j,i)。我们观察这里的运算结果，(i,j)和(1,100)可以看作是线性代数中的向量，向量与向量内积得到标量，而(1@1,1@0)则是一个矩阵，向量和矩阵的内积还是一个向量。如此，我们便得到了表达TMA Tensor所有需要的工具。

### Build TMA Tensors
```CPP
Tensor a = make_tensor(make_inttuple_iter(0,0),
                       make_shape (     4,      5),
                       make_stride(E<0>{}, E<1>{}));
print_tensor(a);
```
```CPP
ArithTuple(0,0) o (4,5):(_1@0,_1@1):
  (0,0)  (0,1)  (0,2)  (0,3)  (0,4)
  (1,0)  (1,1)  (1,2)  (1,3)  (1,4)
  (2,0)  (2,1)  (2,2)  (2,3)  (2,4)
  (3,0)  (3,1)  (3,2)  (3,3)  (3,4)
```
如此，我们便可以得到逻辑坐标到TMA坐标的Layout映射。

# mbarrier
在讲解mbarrier之前，我们简单提一下Ampere时代的下的异步模型。Ampere引入的异步拷贝指令 cp.async 是绑定在当前线程/当前 Warp的异步队列上的。cp.async_commit_group 和 cp.async_wait_group 只能提交或等待当前 Warp 之前发起的异步拷贝。但是在GMEM->SMEM的搬运中，我们通常是一个CTA block中的所有warp/线程共同搬运pipeline的一块，我们必须显式用__syncthreads()进行全局同步以保证进行mma之前该块全都是可用的。这导致的问题就是无论当前线程的数据有没有搬完，都必须等待所有线程搬完数据，这就导致了流水线的stall。

{{< image src="sm80async.png" alt="cp.async" maxWidth="500px" caption="Ampere async pipeline">}}

到了Hopper时代，mbarrier变成了存在于Shared Memory中独立于任何线程的物理硬件计数器，其对所有可见此内存的所有线程可见(e.g. 一个cluster中所有CTA线程)。至此，我们完全可以解耦数据搬运和计算，因为mbarrier全局可见。producer warp负责发起TMA搬运，TMA搬运不会阻塞producer warp。consumer warp和mbarrier同步，当前数据被TMA搬运完成后便执行MMA。多个Warp相互重叠，理想情况下能达到100%的SM利用率。这就是hopper时代新的编程范式Warp Specialize。

{{< image src="mbarrier.png" alt="mbarrier" maxWidth="500px" caption="Hopper warp Specialize">}}


## 工作原理
mbarrier是基于Shared Memory中的整个cluster可见的一块内存和TMA硬件计数器更新进行同步的。这块内存大小为64比特，要求8字节对齐，所以我们通常通过`alignas(16) uint64_t`创建一个mbarrier。mbarrier的同步模型基于arrive-wait。调用 arrive() 意味着当前线程声明自己已经到达同步点，但它不必立即停止执行。调用 wait() 则等待相应阶段完成。

mbarrier内部会跟踪四个变量。分别是
E(Expected Arrival Count)：每轮预期的 arrival 数
A(Pending Arrival Count)：本轮还缺多少次 arrival
T(Transcation Count)：本轮尚未完成的事务量，TMA load 中以字节为单位
P(Phase bit)：当前轮次的奇偶位，0 或 1

只有 A == 0 且 T == 0，本轮才完成。 随后硬件自动翻转 P，并把 A 恢复为 E，供下一轮使用。因此通常只初始化一次，就能反复使用。

我们下面结合CuTe的封装和PTX的语义来讲解mbarrier如何使用和mbarrier内部跟踪的标志位如何标志完成。

### 初始化
```CPP
initialize_barrier(uint64_t& smem_barrier,                 // 64 bits user-manged barrier in smem
                   int thread_count = 1)                   // Thread count expected to arrive on this barrier
{
#if defined(CUTE_ARCH_TMA_SM90_ENABLED)
  uint32_t smem_int_ptr = cast_smem_ptr_to_uint(&smem_barrier);
  asm volatile ("mbarrier.init.shared::cta.b64 [%0], %1;\n"
    :: "r"(smem_int_ptr),
       "r"(thread_count));
#endif
}
```
初始化 initialize_barrier(bar, N) 后：

E = N, A = N, T = 0, P = 0

E 准确的含义是 expected arrival count，即每轮预期收到的 arrival 总量。在这些每次贡献一次 arrival 的接口里，就是相应调用的次数。

例如：

- 128 个线程，每个调用一次 arrive_barrier()：设置 thread_count = 128。
- 1 个线程调用一次 set_barrier_transaction_bytes()，128 个线程调用 wait_barrier()：设置 thread_count = 1。
- 4 个线程，各调用一次 set_barrier_transaction_bytes(bar, Bi)：设置 thread_count = 4，预期事务量累计为 B0 + B1 + B2 + B3。

硬件按 arrival 计数，单个线程可以贡献多次arrive。


### arrive and transcation count

```CPP
arrive_barrier(uint64_t& smem_barrier)                      // 64 bits user-manged barrier in smem
{
#if defined(CUTE_ARCH_TMA_SM90_ENABLED)
  uint32_t smem_int_ptr = cast_smem_ptr_to_uint(&smem_barrier);
  asm volatile(
    "{\n"
    ".reg .b64 state; \n"
    "mbarrier.arrive.shared::cta.b64   state, [%0];\n"
    "}\n"
    :: "r"(smem_int_ptr));
#endif
}
```
这是最基础的arrive，执行该指令会使A--。
```CPP
set_barrier_transaction_bytes(uint64_t& smem_barrier,      // 64 bits user-manged barrier in smem
                              uint32_t bytes)              // Number of bytes transfered by per TMA transaction
{
#if defined(CUTE_ARCH_TMA_SM90_ENABLED)
  uint32_t smem_int_ptr = cast_smem_ptr_to_uint(&smem_barrier);
  asm volatile ("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
    :: "r"(smem_int_ptr),
       "r"(bytes));
#endif
}
```
这条指令执行的是增加预期事务字节数（T），并同时 arrive 一次。得到的结果就是T+=bytes并且A--。

对于绑定了这个 barrier 的 TMA load，拷贝完成后硬件会执行相应的 complete_tx，扣减 T。你能在 copy_sm90_tma.hpp (include/cute/arch/copy_sm90_tma.hpp:69) 中看到指令上的 mbarrier::complete_tx::bytes。


### wait and phase bit
phase_bit解决的是同一个 barrier 被反复使用时，等待者如何区分轮次的问题。这里有两个phase bit，一个是mbarrier中由硬件自动翻转的标志位，我们以P表示，其翻转发生在本轮完成时，另一个是线程私有的，用于跟踪当前线程等待哪个轮次的标志位，我们以phase bit表示，此标志位的翻转由编程者控制。

```CPP
wait_barrier(uint64_t& smem_barrier,                       // 64 bits user-manged barrier in smem
             int phase_bit)                                // Current phase bit the barrier waiting to flip
{
#if defined(CUTE_ARCH_TMA_SM90_ENABLED)
  uint32_t smem_int_ptr = cast_smem_ptr_to_uint(&smem_barrier);
  asm volatile(
    "{\n"
    ".reg .pred                P1;\n"
    "LAB_WAIT:\n"
    "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
    "@P1                       bra DONE;\n"
    "bra                   LAB_WAIT;\n"
    "DONE:\n"
    "}\n"
    :: "r"(smem_int_ptr),
       "r"(phase_bit));

#endif
}
```
它的含义是等待 phase_bit 所代表的那一轮P结束。即A == 0 且 T == 0时。此时A会恢复为E。

如果没有P用于标志轮次，因为A的自动恢复，我们就会遇到错误等待的问题。我们来看这个例子

以一个线程发起总共 4096 字节的 TMA load 为例：

| 编号 | 时刻 | 剩余 arrival：A | 剩余字节：T | phase：P |
|---|---|---:|---:|---:|
| 1 | initialize_barrier(bar, 1) 后 | 1 | 0 | 0 |
| 2 | set_barrier_transaction_bytes(bar, 4096) 后 | 0 | 4096 | 0 |
| 3 | TMA 完成其中 2048 字节 | 0 | 2048 | 0 |
| 4 | 全部完成，硬件进入下一轮 | 1，已重置 | 0 | 1 |

如果线程在 3-4 之间发起wait，线程会看到A=0 T=2048，这时候等待T==0即可。但是如果线程在4之后发起wait，线程会看到A=1 T=0，线程会认为仍然不满足结束结束条件，导致错误的等待。

我们这时候就可以理解标志位的作用了，但是如果线程在4之后发起wait，线程会看到A=1 T=0 P=1，此时虽然A！=0，但线程看到标志位P之后得知此mbarrier标记的是下一阶段，线程wait的P=0的阶段已经完成。值得注意的是，phase_bit并不会自动翻转，需要编程者显式在wait后调用phase_bit^=1。

同时这里也有一个问题，P只有1bit，只能区分两个相邻的阶段，如果发生了两个阶段的相位差，可能会造成死锁的问题。

这个例子也说明为什么 TMA 场景下常用 thread_count = 1：唯一的 arrival 来自发起线程执行的 set_barrier_transaction_bytes()，而数据是否传完由另一项 T 跟踪。

如果把这里的 thread_count 错设成 128，实际只执行一次 arrival，那么即使 TMA 全部完成，仍然缺 127 次 arrival，等待也无法结束。


# Wrap up
硬件的异步性释放了
