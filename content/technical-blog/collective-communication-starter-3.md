+++
title = '集合通讯学习2-内存一致性模型'
date = '2026-11-17T17:25:30+09:00'
draft = true
description = '首先讲解内存一致性模型的概念，然后从CUDA的同步语义出发，推导Ring AllReduce的数据流、同步依赖与性能模型'
readingTimeText = '阅读此文大概需要35分钟'
tags = ['NCCL','Collective Communication','CUDA','Distributed Training','NVSHMEM']
categories = ['Technical Blog']
+++

# 写在前面

在卡内以及卡间进行通信的时候，我们需要一系列机制和同步原语保证数据的正确读取和写入。这篇先介绍内存的一致性模型和关键的原子性、顺序性和可见性概念，再结合Ring AllReduce展开其中必须的同步节点，并分析它们如何影响性能。

为了方便讨论，后面的多卡例子采用一个rank对应一张GPU的配置。

# 原子性、顺序性和可见性

我们先看这样一段代码，读者可以先思考一下这段代码会有什么问题。在这里我们认为device0和device1用的是统一内存空间。

``` CPP
device0:
data=67;
flag=1;

device1:
while(!flag){
    //sleep for a while
}
if(flag){
    //do something with data
    flag=0;
}
```

我们的问题是，当device1看到flag==1，device能否读到正确的data。

这个问题的核心是可见性问题，我们在集合通信中经常会处理此类问题。这个问题的答案是flag已经写入不代表data可见，其原因可能有乱序执行，内存一致性模型，编译器优化和内存通路。我们不能仅凭源代码的顺序就判定其顺序性或者可见性，尤其是在这个异步与乱序硬件大行其道的年代，我们需要在代码中添加格外的fence或者sync来保证硬件行为与期望一致。

我们接下来将介绍原子性、顺序性和可见性这三个在内存一致性模型中最重要的三个概念。

## 原子性

假设两个线程都要把同一个计数器加1，初始值为7。普通的`counter += 1`可以拆成读取、加法和写回。

``` plain text
counter=7
thread0 counter+=1
thread1 counter+=1

预期：9
丢失一次更新时：8
```

这里会发生数据竞争（data race）的情况，在CPP中属于未定义行为，执行结果不保证两个线程都能执行正确的加法。

为了解决这个问题，我们引入了原子性的概念。原子的read-modify-write把一次“读取旧值、计算、写回”作为不可分割的操作。两个线程使用作用域匹配的整数`atomicAdd`时，后一次更新会基于前一次更新后的值进行，不会因为上述交错而丢失一次加法。

但是，我们这里要强调原子性和顺序性和可见性的区别。**对某个地址的更新是原子的，不代表这个地址周围的其他读写也有了顺序保证**。例如，传统`atomicAdd`、`atomicExch`采用relaxed语义；把`ready`改成`atomicExch(ready, 1)`，本身不能发布前面写入的整个payload。这一点可以在[CUDA Atomic Functions](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#atomic-functions)中确认。

CUDA规定原子操作还带有scope。scope规定了原子操作的原子域。

| scope | 需要覆盖的参与者 |
| --- | --- |
| `cuda::thread_scope_block` | 同一个thread block中的线程 |
| `cuda::thread_scope_device` | 同一张GPU上的线程 |
| `cuda::thread_scope_system` | 满足平台与内存条件的CPU、GPU等系统参与者 |


## 顺序性

顺序性为跨作用域的内存操作提供了严格的顺序保证。

现在假设payload和ready都位于consumer能够访问的内存里。producer按照源代码顺序执行：

``` plain text
写 payload[0]
写 payload[1]
写 ready = 1
```

我们真正需要的保证是：consumer在观察到这次`ready = 1`之后，能够读取前面发布的两项payload。源代码中的先后排列，本身不足以建立跨线程的这条关系。

在同一GPU上，可以用release/acquire表达这次发布。

``` C++
#include <cuda/atomic>

using ReadyFlag = cuda::atomic<int, cuda::thread_scope_device>;

__device__ void publish(int* payload, ReadyFlag* ready) {
    payload[0] = 11;
    payload[1] = 22;
    ready->store(1, cuda::memory_order_release);
}

__device__ int receive(const int* payload, ReadyFlag* ready) {
    while (ready->load(cuda::memory_order_acquire) != 1) {
        // wait for a while
    }
    return payload[0] + payload[1];
}
```

release store与读到它的acquire load建立同步关系，payload的写入因而happens-before后续读取。在没有其他写入者、payload不会被提前覆盖的前提下，`receive`得到33。[CUDA Scoped Atomics](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html#scoped-atomics)介绍了这类发布关系。


## 可见性

可见性总是相对于一个观察者而言。我们关心的是：consumer在满足协议条件之后读取某个位置，是否能得到producer发布的值。数据位于global memory，甚至数据已经抵达目标显存，都不能单独证明某个正在运行的线程已经建立了读取它所需的同步关系。

前面的release/acquire例子，把发布前的写入和接收后的读取连接了起来。这里不需要把所有payload访问都改成atomic；需要atomic的是同步变量，普通payload通过happens-before关系避免并发冲突。

对一个block内的普通内存读写，正确使用`__syncthreads()`可以同时实现线程会合和相应的内存可见性；它不覆盖其他block或其他GPU。对于异步搬运，还必须使用该搬运机制规定的完成等待，不能仅凭线程们走到同一行代码就认为搬运完成。

### 跨GPU：把payload和通知绑定起来

回到上一篇的NVSHMEM。跨GPU时，我们可以用put-with-signal发布消息，再由接收端用signal wait观察它，而不用自己猜测远端写入和flag到达的先后。

下面仍然是一次性通信片段：每个PE已对称分配`inbox`、`outgoing`和一个自然对齐的`uint64_t`类型的`ready`；ready已初始化为0，初始化在通信开始前完成同步。发送由一个GPU线程发起，outgoing已经准备好；每个inbox只有一个发送者，本例不复用接收槽。

``` C++
// 发送端：inbox、ready是本PE的对称地址，peer指定目标PE。
nvshmem_putmem_signal_nbi(inbox, outgoing, nbytes,
                          ready, 1, NVSHMEM_SIGNAL_SET, peer);

// 等待该发送完成，随后才可以覆盖outgoing。
nvshmem_quiet();
```

``` C++
// 接收端：等待本PE的ready，再由同一线程使用本地inbox。
nvshmem_signal_wait_until(ready, NVSHMEM_CMP_EQ, 1);
consume(inbox);  // 应用自己的device函数。
```

这里使用的是本PE上的对称地址加目标PE编号，不能把另一张GPU的裸指针直接套进来。[NVSHMEM Memory Model](https://docs.nvidia.com/nvshmem/api/latest/gen/mem-model.html#pointers-to-symmetric-objects)定义了这种寻址方式。

put-with-signal保证该signal通知与这次payload交付关联；它不会把一段大payload变成原子写入，也不代表所有先前无关的传输都已完成。接收端使用[NVSHMEM signal wait](https://docs.nvidia.com/nvshmem/api/latest/gen/api/sync.html#nvshmem-signal-wait-until)配合这次通知，而不是直接用普通load轮询signal。发送端的quiet则解决源buffer的完成问题。这是[Signaling Operations](https://docs.nvidia.com/nvshmem/api/latest/gen/api/signal.html#nvshmem-put-signal-nbi)提供的组合语义。

如果接收端由一个线程等待、整个CTA消费，就还需要把等待结果通过CTA内的同步传递给其他线程。若同一个槽要反复使用，则还必须处理轮次与消费完成通知；单纯反复写`ready = 1`无法区分旧消息和新消息。

# AllReduce

把同步概念放在一边，我们先确认要计算什么。假设有`p`个rank，每个rank持有同样长度的数组`x_r`。对于sum AllReduce，每个rank最后都需要得到：

``` plain text
y[i] = x_0[i] + x_1[i] + ... + x_(p-1)[i]
```

例如四个rank各有四个元素：

``` plain text
rank0: [   1,    2,    3,    4]
rank1: [  10,   20,   30,   40]
rank2: [ 100,  200,  300,  400]
rank3: [1000, 2000, 3000, 4000]

每个rank的目标输出：
       [1111, 2222, 3333, 4444]
```

这里计算的是求和；若训练需要平均梯度，还要按相应约定处理平均系数。我们用整数方便手算。真实浮点加法不满足严格的结合律，改变归约顺序可能改变舍入结果，所以换算法后不应默认与另一种归约顺序逐bit相同。

把所有数据交给一个root求和，再广播结果，可以实现AllReduce。但这样容易把通信压力集中在root上。Ring的思路是让不同rank负责不同片段的最终归约，并让所有环上的边同时工作。

## Ring AllReduce

### 切分数据与约定方向

我们选择下面这条逻辑环：

``` plain text
rank0 -> rank1 -> rank2 -> rank3 -> rank0
```

每个rank向后继发送，从前驱接收。前驱和后继由环上的顺序决定，不代表物理上一定存在一条直连链路；本例只是恰好按rank编号排成环。

把每个输入切成`p`块，编号为`chunk0`到`chunk(p-1)`。同一chunk编号在所有rank上对应相同的元素范围。四元素例子中，一个chunk只有一个元素；真实通信中，一个chunk通常是一段连续数组。

为分析通信量，后面用`N`表示**每个rank完整输入的字节数**，先假设它能被`p`等分，每块为`N / p`字节。这是讲解算法的假设，不是`ncclAllReduce`要求元素数量能被rank数整除。

Ring AllReduce分成两个语义阶段：

``` plain text
ReduceScatter：每个rank得到一块完整归约结果
AllGather：    把这些完整结果传播到所有rank
```

我们选择一种让rank `r`在第一阶段结束时持有`chunk r`的编号方式。其他讲解可能把结果放在`chunk (r+1) % p`，那通常只是起始发送块的选择不同，接着的AllGather必须匹配这个归属。

### ReduceScatter：沿环累加

第一步，每个rank发送自己编号前一块的数据：

``` plain text
rank0 -- chunk3 =    4 --> rank1
rank1 -- chunk0 =   10 --> rank2
rank2 -- chunk1 =  200 --> rank3
rank3 -- chunk2 = 3000 --> rank0
```

接收方把收到的部分和，与自己输入中**相同chunk编号**的数据相加。比如rank0收到chunk2的3000，加上本地chunk2的3，得到3003；rank1收到chunk3的4，加上本地chunk3的40，得到44。

第二步开始，每个rank继续发送上一步刚刚得到的部分和，接收方再加入自己这一份。下面列出每轮接收并归约之后，新得到的那一块；表格没有列出的块，并不表示它们已经完成了归约。

| step | rank0新得到 | rank1新得到 | rank2新得到 | rank3新得到 |
| --- | --- | --- | --- | --- |
| 0 | chunk2 = 3003 | chunk3 = 44 | chunk0 = 110 | chunk1 = 2200 |
| 1 | chunk1 = 2202 | chunk2 = 3033 | chunk3 = 444 | chunk0 = 1110 |
| 2 | chunk0 = 1111 | chunk1 = 2222 | chunk2 = 3333 | chunk3 = 4444 |

单独沿着chunk0追踪一次，就能看清楚整个过程：

``` plain text
rank1的10
  -> rank2加入100，得到110
  -> rank3加入1000，得到1110
  -> rank0加入1，得到1111
```

一个chunk起点已经包含一个rank的贡献，经过`p - 1`次传递，每次加入一个新rank的贡献，最后恰好包含全部`p`份输入。与此同时，另外`p - 1`个chunk也在环的其他位置做相同的事情。

ReduceScatter结束后，rank0有完整的chunk0，rank1有完整的chunk1，以此类推。每个rank尚未拥有完整输出，但所有结果块已经分散地计算好了。

### AllGather：传播完整结果

这一阶段不再做加法。每个rank先发送自己已经归约好的chunk，随后转发上一步收到的完整chunk。

仍然只列每轮新收到的块：

| step | rank0新收到 | rank1新收到 | rank2新收到 | rank3新收到 |
| --- | --- | --- | --- | --- |
| 0 | chunk3 = 4444 | chunk0 = 1111 | chunk1 = 2222 | chunk2 = 3333 |
| 1 | chunk2 = 3333 | chunk3 = 4444 | chunk0 = 1111 | chunk1 = 2222 |
| 2 | chunk1 = 2222 | chunk2 = 3333 | chunk3 = 4444 | chunk0 = 1111 |

再经过`p - 1`步，每个rank都收到了其余结果块，得到`[1111, 2222, 3333, 4444]`。注意这一阶段收到的数据直接写入相应chunk；再加一次本地输入就重复计数了。

### 用索引表达算法

下面的伪代码把两个阶段写在一起。`work[j]`表示一整个chunk，`+=`表示逐元素归约；`sendrecv`是抽象的双向交换，不是NCCL的同名API。它同时推进发送与接收，返回时发送源可复用，收到的数据也已经可以读取。所有rank按一致的阶段与step进行匹配。

``` plain text
prev = (rank - 1 + p) % p
next = (rank + 1) % p
work = copy(local_input)

for step = 0 .. p-2:                       // ReduceScatter
    send_idx = (rank - step - 1 + p) % p
    recv_idx = (rank - step - 2 + p) % p
    tmp = sendrecv(to=next, data=work[send_idx], from=prev)
    work[recv_idx] += tmp

// 此时，只有work[rank]保证是完整归约结果。

for step = 0 .. p-2:                       // AllGather
    send_idx = (rank - step + p) % p
    recv_idx = (rank - step - 1 + p) % p
    tmp = sendrecv(to=next, data=work[send_idx], from=prev)
    work[recv_idx] = tmp
```

这里可以检查两个不变量。第一，rank `r`的`recv_idx`总等于其前驱这一轮的`send_idx`，所以相邻rank对chunk编号的理解一致。第二，ReduceScatter最后一轮的`recv_idx`恰好是`r`，与AllGather的初始归属一致。

不能把这里的`sendrecv`机械地替换成“所有rank先blocking send，返回后再recv”。若send依赖对方先贴出接收请求，就会形成环形等待。它需要能够共同推进收发的通信机制。

### 每一步究竟同步在哪里

算法表格把每一步写得整整齐齐，真实执行却不会让四张GPU同时走到同一行。某个rank可能正在转发上一片数据，另一个rank已经开始下一片，第三个rank暂时在等网卡。

对一条通信边，我们需要建立下面两条方向相反的关系：

``` plain text
发送方                              接收方
写入payload -- 发布本轮ready ------> 等待本轮ready，读取payload
等待槽位可复用 <------ 返回credit -- 确认旧payload不再被使用
```

把它套进Ring，每一处依赖就有了具体含义。

| 依赖位置 | 继续执行前需要成立的条件 | 缺失时的问题 |
| --- | --- | --- |
| 本地计算到首次发送 | 源chunk已经生成，发送者能读取它 | 发出旧梯度或未写完的数据 |
| 接收到归约 | 本轮chunk已交付，计算线程完成接收同步 | 把新旧数据混在一起求和 |
| 归约到转发 | 本地这份贡献已加入，发送者能读取新的部分和 | 某个rank的贡献被遗漏 |
| 发送源buffer复用 | 通信不再读取旧源buffer | 传输途中数据被覆盖 |
| 接收槽复用 | 接收者及后续转发不再引用槽中的旧数据 | 下一片覆盖尚未消费的数据 |
| 最后接收到下游计算 | 所需结果块已完成并对下游可见 | optimizer读到不完整梯度 |

上面的`sendrecv`抽象替我们处理了其中一些条件。若自己写GPU-initiated通信kernel，就要把这些条件落实到signal、wait、completion和buffer管理上。

假设某条边有`K`个循环使用的接收槽，可以用从1开始的序号`seq`标识消息，槽号为`(seq - 1) % K`，ready和credit初值都为0。前`K`条消息使用初始空槽；之后发送第`seq`条消息前，要确认该槽第`seq - K`条消息已经消费完成。

接收者等待这个槽的`ready == seq`，完成读取后再返回对应credit。如果它还要从这个槽异步转发数据，则必须等转发不再读取该槽后才能返还credit。这里假设序号在运行期间不回绕，每条边只有一个发送者和一个接收者。

序号解决“我等的是哪一轮”，credit解决“这一块空间能否覆盖”，二者都不能代替payload的交付顺序与完成保证。这也是为什么一个反复清零、置1的flag，往往不足以支撑多槽流水线。

### 两个阶段之间需要全局barrier吗

不需要为了算法本身在每个step后让所有rank会合。每个rank依赖的是对应的输入chunk和相邻rank的buffer状态，而不是所有rank都完成了某个step。

ReduceScatter和AllGather之间也可以按chunk衔接。一个chunk完成最后一次归约后，就能开始传播它的完整结果；其他chunk可以仍处于归约过程中。消费者只需要等待自己真正使用的结果就绪。

这个衔接能在[NCCL v2.27.7-1的Ring实现](https://github.com/NVIDIA/nccl/blob/v2.27.7-1/src/device/all_reduce.h)里直接看到。`runRing`中的主要操作对应如下：

| 内部操作 | 在数据流中的作用 |
| --- | --- |
| `directSend` | 发送最初的本地chunk |
| `directRecvReduceDirectSend` | 接收部分和，加入本地贡献，继续转发 |
| `directRecvReduceCopyDirectSend` | 完成最后一次归约，保存结果并开始传播 |
| `directRecvCopyDirectSend` | 保存并转发完整结果 |
| `directRecv` | 接收最后缺少的结果块 |

这里的融合操作把ReduceScatter的末端和AllGather的开头接了起来。实际实现还按channel划分工作，并把大块进一步分片流水执行，所以语义上的`2(p - 1)`轮，并不等于这么多次kernel launch。

这张表只是在解释该版本的Ring路径，并不是说任意`ncclAllReduce`都会走Ring。对应用而言，NCCL提供的是collective的语义与stream依赖，内部算法、协议和拓扑映射由具体实现选择。

### 通信完成如何交给计算stream

假设计算与通信分属两个stream，一次梯度归约可以通过event连接起来。下面仍然省略初始化和错误处理，假设communicator采用通常的blocking配置，调用没有包在NCCL group中；两个event已经创建，所有rank都提交匹配的AllReduce。

``` C++
compute_grad<<<grid, block, 0, compute_stream>>>(sendbuf, count);
cudaEventRecord(grad_ready, compute_stream);

cudaStreamWaitEvent(comm_stream, grad_ready, 0);
ncclAllReduce(sendbuf, recvbuf, count,
              ncclFloat, ncclSum, comm, comm_stream);
cudaEventRecord(reduced, comm_stream);

cudaStreamWaitEvent(compute_stream, reduced, 0);
optimizer_step<<<grid, block, 0, compute_stream>>>(recvbuf, count);
```

第一个event保证通信不会提前读取梯度，第二个event保证optimizer不会提前读取归约结果。`cudaStreamWaitEvent`为后续工作建立依赖，CPU不必在这里等待GPU完成；其语义见[CUDA Stream Management](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__STREAM.html)。

这个例子表达的是正确的依赖链。真正要实现重叠，还需要让其他独立计算在通信期间执行，例如在一桶梯度通信时计算后面的梯度。单纯创建两个stream，不会让有数据依赖的工作自动重叠。

### 通信量与时间模型

现在可以计算Ring的成本。假设`p >= 2`，每个rank的输入大小为`N`字节，各chunk等大，暂时忽略flag、协议头、对齐和尾块。

| 阶段 | 逻辑步数 | 每rank每步发送 | 每rank累计发送 | 每rank累计接收 |
| --- | --- | --- | --- | --- |
| ReduceScatter | `p - 1` | `N / p` | `(p - 1)N / p` | `(p - 1)N / p` |
| AllGather | `p - 1` | `N / p` | `(p - 1)N / p` | `(p - 1)N / p` |
| 总计 | `2(p - 1)` | `N / p` | `2(p - 1)N / p` | `2(p - 1)N / p` |

所以常见的`2(p - 1)N / p`指的是每rank的发送量，接收量同样多。若统计发送加接收，应是`4(p - 1)N / p`。若统计整个环传输的payload，只加各rank发送量即可，得到`2(p - 1)N`，不能再把接收重复算一遍。

以四rank、四个32位元素的例子来说，`N = 16`字节，每步发送4字节，总共六步，因此每rank发送24字节，也接收24字节。

发送与接收在理想全双工路径上可以同时进行。所以用链路的**单向有效带宽**估算时间时，不能直接拿“发送加接收”的48字节除以它。这里还假设收发没有受到共享注入带宽等额外约束。

再定义几个量：

| 符号 | 含义与单位 |
| --- | --- |
| `alpha` | 一步传输的固定延迟，单位为秒，包含模型中未单列的控制开销 |
| `beta = 1 / B` | 每字节传输时间，`B`为有效单向带宽，单位为byte/s |
| `gamma` | 每字节本地归约的有效成本，单位为秒/byte |
| `T_launch` | 本次操作额外的启动成本 |

先采用通信与归约成本直接相加的一阶模型。ReduceScatter里，每rank对收到的`(p - 1)N / p`字节做归约；AllGather只传递完整结果。因此：

``` plain text
T_RS   ≈ (p - 1)alpha + (p - 1)N/p * beta + (p - 1)N/p * gamma
T_AG   ≈ (p - 1)alpha + (p - 1)N/p * beta

T_ring ≈ T_launch + 2(p - 1)alpha
                  + 2(p - 1)N/p * beta
                  +   (p - 1)N/p * gamma
```

真实kernel可以重叠收发、归约与不同slice的工作，内存带宽和链路也可能相互争用，所以这个式子不是精确预测器，也不是无条件的上下界。它主要用来区分延迟项、带宽项和本地归约项。

举一个纯模型计算的例子：假设`p = 4`，`alpha = 2 us`，`B = 25 GB/s`，其中`GB = 10^9 bytes`，暂时忽略`gamma`和额外启动成本。

| 每rank输入大小 | 延迟项 | 带宽项 | 模型总时间 |
| --- | --- | --- | --- |
| 1 KiB | 12 us | 约0.061 us | 约12.06 us |
| 1 MiB | 12 us | 约62.91 us | 约74.91 us |

这些数字只是代入公式的结果，不是某张GPU或某个集群的实测性能。它们说明同一条Ring在消息大小变化后，瓶颈会从固定延迟转向payload传输。

当`N`足够大、链路比较均衡时，每rank发送量随`p`增大趋近`2N`，Ring能够均匀地分摊通信，并保持稳定的带宽效率。这是它常用于大消息的重要原因。在普通点对点通信、均衡链路等模型下，它具有很好的通信量性质；有网络内归约、不同层级带宽或不同连接限制时，不能直接据此断言Ring总是最优。

当`N`很小时，`2(p - 1)alpha`更突出，rank越多，环上依赖链越长。Tree等算法可以缩短通信的依赖深度，因此小消息下可能更有优势。具体选择还要看消息切分、硬件拓扑和实现，不能只比较算法名字。

### 为什么同步会改变带宽

前面的公式把很多控制成本放进了alpha，但在kernel里，这些成本都有来源：轮询ready、等待credit、执行完成等待、组织CTA内同步，以及等待前驱把数据生产出来。

如果每传一小片数据都调用一次范围很大的quiet，并且必须等它返回才能发送下一片，那么同时在途的数据量可能不够，链路会反复等待。反过来，完全不等完成就覆盖源buffer，则会破坏数据。性能优化需要让独立的多片数据同时推进，再在真正要读取或复用的位置等待相应条件。

用接收槽来估算这一点。假设有`K`个槽，每槽承载`q`字节，一次发送到对应credit返回的周转时间约为`tau`。在这个简化窗口模型里，可持续吞吐还受到下面的限制：

``` plain text
窗口容量 = K * q
窗口限制的带宽 ≲ K * q / tau

想维持带宽B，需要有大约 B * tau 字节的在途容量。
```

这不是增加buffer就一定变快的承诺。slice太小会让通知与轮询成本占比上升，slice太大又会推迟下一跳开始工作的时间；多个channel能够提供并行度，也会消耗SM、寄存器和内存带宽。合适的粒度取决于通信路径和计算负载。

全局barrier会让本来只依赖某一块数据的rank，也等待其他无关块。改成相邻rank之间按chunk同步，可以减少这类等待。不过慢rank仍然会通过数据依赖和credit向环上传播阻塞；没有全局barrier，并不代表消除了负载不均衡。

### algbw与busbw

看`nccl-tests`时，经常同时看到`algbw`和`busbw`。对AllReduce，它们使用的口径是：

``` plain text
algbw = N / T
busbw = algbw * 2(p - 1) / p
```

`algbw`表示应用每秒完成多少输入数据的AllReduce；`busbw`应用通信量修正因子，便于与硬件通信能力比较。例如四个rank时，修正系数为1.5。这个定义来自[NCCL Tests Performance](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)。

`busbw`是按约定换算的指标，不是逐条链路的硬件计数，也不能单凭它判定内部一定用了Ring。比较多NIC、多channel或分层网络的结果时，还需要明确瓶颈链路和带宽聚合范围。

# 写在最后

从producer/consumer到Ring AllReduce，我们一直在处理同一类依赖：谁生成数据，谁发布就绪，谁等待并消费，谁确认buffer可以进入下一轮。原子性保护同步状态，完成性界定操作进行到哪里，顺序性把数据与通知连接起来，可见性则落在接收方能否正确读取上。

Ring把这些依赖组织成沿环推进的归约与传播。理解每一块数据的归属、生命周期和等待条件之后，再读通信kernel里的flag、step、credit以及各种fence，就能把它们对应回具体的数据流，而不只是看到一串同步指令。

# Reference

- [CUDA C++ Programming Guide：Memory Fence Functions、Atomic Functions](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#memory-fence-functions)
- [CUDA Programming Guide：Advanced Kernel Programming](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html)
- [libcu++：Memory Model](https://nvidia.github.io/cccl/unstable/libcudacxx/extended_api/memory_model.html)
- [CUDA Runtime API：Stream Management](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__STREAM.html)
- [NCCL：CUDA Stream Semantics](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/streams.html)
- [NVSHMEM：Memory Model](https://docs.nvidia.com/nvshmem/api/latest/gen/mem-model.html)
- [NVSHMEM：Memory Ordering](https://docs.nvidia.com/nvshmem/api/latest/gen/api/ordering.html)
- [NVSHMEM：Signaling Operations](https://docs.nvidia.com/nvshmem/api/latest/gen/api/signal.html)
- [NVSHMEM：Point-To-Point Synchronization](https://docs.nvidia.com/nvshmem/api/latest/gen/api/sync.html)
- [NCCL v2.27.7-1：src/device/all_reduce.h](https://github.com/NVIDIA/nccl/blob/v2.27.7-1/src/device/all_reduce.h)
- [NCCL Tests：Performance](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)
