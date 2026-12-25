import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.layers import Lambda

class Mamba2Block(layers.Layer):
    def __init__(self, d_model, d_state=64, d_conv=4, expand=2, **kwargs):
        super(Mamba2Block, self).__init__(**kwargs)
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)

    def build(self, input_shape):
        self.in_proj = layers.Dense(self.d_inner * 2, use_bias=False)
        
        self.conv1d = layers.Conv1D(
            filters=self.d_inner,
            kernel_size=self.d_conv,
            padding='same',
            groups=self.d_inner, 
            name="mamba_conv1d"
        )
        
        # 3. 状态投影：生成 B, C 和 dt (控制选择性扫描的关键参数)
        # 这里简化了 Mamba-2 的 SSD 矩阵生成逻辑
        self.x_proj = layers.Dense(self.d_state * 2 + self.d_inner, use_bias=False)
        self.dt_proj = layers.Dense(self.d_inner, use_bias=True)
        
        # 4. 输出投影层
        self.out_proj = layers.Dense(self.d_model, use_bias=False)
        
        # 5. 状态参数 A
        self.A = self.add_weight(
            name="A", shape=(self.d_inner,), 
            initializer=tf.keras.initializers.Constant(-1.0),
            trainable=True
        )
        super(Mamba2Block, self).build(input_shape)

    def call(self, x):
        # x shape: (Batch, Time, d_model)
        batch_size = tf.shape(x)[0]
        seq_len = tf.shape(x)[1]

        # 分支投影
        z_x = self.in_proj(x)
        z, x_inner = tf.split(z_x, 2, axis=-1)

        # 局部卷积提取
        x_inner = self.conv1d(x_inner)
        x_inner = tf.nn.silu(x_inner)

        # SSD 选择性线性扫描简化版
        # 在 Mamba-2 中，这可以理解为一种带有衰减系数的时间衰减加权
        dt = tf.nn.softplus(self.dt_proj(x_inner))
        dA = tf.exp(dt * self.A) # 离散化后的状态转移矩阵
        
        scan_state = tf.math.cumprod(dA, axis=1) * x_inner
        
        y = scan_state * tf.nn.silu(z)
        return self.out_proj(y)

def bidirectional_mamba_block(x, d_model):
    m_forward = Mamba2Block(d_model=d_model)(x)
    
    x_reversed = Lambda(lambda t: tf.reverse(t, axis=[1]))(x)
    m_backward = Mamba2Block(d_model=d_model)(x_reversed)
    m_backward =Lambda(lambda t: tf.reverse(t, axis=[1]))(m_backward)
    
    out = layers.Add()([m_forward, m_backward])
    out = layers.LayerNormalization()(out)
    return out



def soft_wavelet_refinement(input_tensor, filters):
    shifted_x = kops.roll(input_tensor, shift=-1, axis=1)
    high_pass = input_tensor - shifted_x  # 差分映射
    
    low_feat = Conv1D(filters, 3, padding='same', use_bias=False)(input_tensor)
    low_feat = BatchNormalization()(low_feat)
    low_feat = Activation('elu')(low_feat)
    
    high_feat = Conv1D(filters, 3, padding='same', use_bias=False)(high_pass)
    high_feat = BatchNormalization()(high_feat)
    high_feat = Activation('elu')(high_feat)
    

    gate = Conv1D(filters, 1, activation='sigmoid')(input_tensor)
    refined = low_feat * (1.0 - gate) + high_feat * gate
    
    return refined


class CrossModalBridge(layers.Layer):
    def __init__(self, num_heads=8, **kwargs):
        super().__init__(**kwargs)
        self.num_heads = num_heads

    def build(self, input_shape):
        d_model = input_shape[-1]
        self.d_model = d_model
        
        self.mha_eeg = layers.MultiHeadAttention(num_heads=self.num_heads, key_dim=d_model // self.num_heads)
        
        self.acoustic_queries = self.add_weight(
            name="acoustic_prior",
            shape=(1, 9, d_model), 
            initializer="glorot_uniform",
            trainable=True
        )
        
        self.cross_attn = layers.MultiHeadAttention(num_heads=self.num_heads, key_dim=d_model // self.num_heads)
        
        self.layernorm = layers.LayerNormalization()
        self.gate = layers.Dense(d_model, activation='sigmoid')
        super().build(input_shape)

    def call(self, eeg_features, training=False):
        batch_size = tf.shape(eeg_features)[0]
        
        eeg_refined = self.mha_eeg(eeg_features, eeg_features)
        eeg_refined = self.layernorm(eeg_refined + eeg_features)
        
        queries = tf.tile(self.acoustic_queries, [batch_size, 1, 1])
        bridged_features = self.cross_attn(query=queries, value=eeg_refined, key=eeg_refined)
        
  
        g = self.gate(bridged_features)
        output = (1.0 - g) * eeg_refined + g * bridged_features
        
        return self.layernorm(output)

    def compute_output_shape(self, input_shape):
        return input_shape
  

def unet_post_net_128_v2(main_out_2d, neural_features, output_shape=128):
    
    
    cond = layers.Dense(16)(neural_features)
    cond = layers.Reshape((9, 16, 1))(cond)
    cond = layers.Conv2D(1, (2, 1), padding='valid')(cond)
    
    combined = layers.Concatenate(axis=-1)([main_out_2d, cond]) 
    
    c1 = layers.Conv2D(32, (3, 3), activation='swish', padding='same')(combined)
    c2 = layers.Conv2D(32, (3, 3), activation='swish', padding='same', dilation_rate=2)(c1)
    
    res = layers.Conv2D(1, (1, 1), activation='linear')(layers.Add()([c1, c2]))
    return layers.Flatten()(res)
