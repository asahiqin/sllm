# llama.c

## Struct
- Config:
  - dim: Transform维度
  - hidden_dim
  - n_layers
  - n_heads
  - n_kv_heads
  - vocab_size
  - seq_len
- TransformerWeights 权重
  - token_embedding_table
  - rmsnorms
    - rms_att_weight
    - rms_ffn_weight
  - 矩阵乘法权重
    - wq, wk, wv, wo
  - ffn权重
    - w1,w2,w3
  - final rmsnorm
    - rms_final_weight
  - （可选）分类器权重
    - wcls  
- RunState 可能是一种为运行时设计的预留空间
  - x, xb, xb2, hb, hb2, q, k, v, att, logits, key_cache, value_cache
- Tansformer
  - config
  - wieghts
  - state
  - fd: 为内存映射设计的文件解释器
  - data: 内存映射指针
  - file_size: checkpoint?文件的byte大小 

- TokenIndex
- Tokenizer 分词器
  - vocab 词
  - vocab_scores 词分数？
  - sorted_vocab 排列好的词？
  - vocab_size ?词大小
  - max_token_length 最大token长度
  - byte_pieces 层存储单个字节的string

- ProbIndex top-p sampling
- Sampler 采样器
  - vocab_size 词大小
  - probindex: top-p采样
  - temperature
  - topp
  - rng_state
## Function

### 内存与数据
- malloc_run_state 分配运行时空间
- free_run_state 释放空间
- memory_map_weights 将内存预留好的数据绑定到TransformerWieghts上
- read_checkpoint
- build_transformer Builder
- free_transformer 释放

### 神经网络
- rmsnorm
- softmax
- matmul
- **forward** ? 向前传播

### Token
- compare_tokens 等同于 strcmp
- build_tokenizer Builder
- free_tokenizer 释放
- **decode**
- safe_printf
- str_lookup
- **encode**

### 采样
- sample_argmax
- sample_mult
- compare
- **sample_topp**
- build_sampler Builder
- free_sampler
- random_u32, random_f32
- **sample**

### 工具
- time_in_ms
- read_stdin

### 循环
- **generate**
- **chat**

## Pipeline
- main:
parser_cli
-> (prepare)
-> build_transformer 
-> build_tokenizer
-> build_sampler
-> (run!)
-> generate
-> chat
-> (free)
-> free_sample, free_tokenize, free_tansformer

- forwrad: 输入当前token与位置pos
lookup
-> foreach_layers
  -> handle_attention
  -> handle_ffn SwiGLU
-> output_logits

handle_attention
-> rmsnorm_calucate 算出q,k,v
-> RoPE 对q,k施加RoPE
-> store_k_v
-> multi_head_calculation 多头注意力计算


- decode
get_piece 
-> strip
-> 字节回退

- encode
check_null 
-> sort vocabulary 懒加载优化
?-> add_BOS_token 加上序列开始标识符
-> add_space_prefix 加上前缀空格
-> make_input_into_utf8
-> merge_best_consecutive 贪心合并最佳的连续片段

- sample_topp


- sample
filter_probindex 剪枝，过滤掉概率极小的词
-> sort
-> 随机抽样 


## Notes
- ffn: 前馈神经网络
- wq: Query投影矩阵 正在寻找什么信息
- wk: Key投影矩阵 当前token能提供什么检索标签
- wv: Value投影矩阵 q与k匹配成功输出
- wo: Output投影矩阵 多头注意力机制中，每个head只关注不同的维度特征，要将这些head重新映射回残差流的统一坐标中
- multi_head: 多头注意力
- RoPE: 旋转位置编码，解决相对位置计算问题
$$
(R_m q)^T(R_n K) = q^T R_m^T R_n k = q^T R_{-m} R_n k = q^T R_{n-m} k
$$
$R_\theta$ 为旋转矩阵

-
