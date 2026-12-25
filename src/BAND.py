import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.layers import Conv1D, concatenate, Dense, Reshape, Activation, Add
from tensorflow.keras.layers import BatchNormalization, Dropout ,MultiHeadAttention, LayerNormalization
from tensorflow.keras.layers import  Embedding, GlobalAveragePooling1D, multiply, AveragePooling1D
from tensorflow.keras.layers import  Add, Embedding, Dropout, GlobalMaxPooling1D, Lambda
import keras.ops as ops
from src.mamba import bidirectional_mamba_block, soft_wavelet_refinement, CrossModalBridge
from src.mamba import  unet_post_net_128_v2



def conformer_block(x, head_size, num_heads):
    res = x
    x = LayerNormalization()(x)
    x = Dense(x.shape[-1] * 2, activation="swish")(x)
    x = Dropout(0.1)(x)
    x = Dense(res.shape[-1])(x)
    x = Add()([res, 0.5 * x]) # 半步残差

    res = x
    x = LayerNormalization()(x)
    attention_output = MultiHeadAttention(key_dim=head_size, num_heads=num_heads)(x, x)
    x = Add()([res, attention_output])

    res = x
    x = LayerNormalization()(x)
    
    x = Conv1D(filters=x.shape[-1], kernel_size=3, padding='same', activation='swish')(x)
    x = Dropout(0.1)(x)
    x = Add()([res, x])

    res = x
    x = LayerNormalization()(x)
    x = Dense(x.shape[-1] * 2, activation="swish")(x)
    x = Dense(res.shape[-1])(x)
    x = Add()([res, 0.5 * x])

    return LayerNormalization()(x)

def cbam_block_1d(input_feature, ratio=8):
    channel = input_feature.shape[-1]
    
   
    avg_pool = GlobalAveragePooling1D()(input_feature)
    max_pool = GlobalMaxPooling1D()(input_feature)
    
    shared_layer_one = Dense(channel // ratio, activation='relu', kernel_initializer='he_normal', use_bias=True)
    shared_layer_two = Dense(channel, kernel_initializer='he_normal', use_bias=True)
    
    avg_out = shared_layer_two(shared_layer_one(avg_pool))
    max_out = shared_layer_two(shared_layer_one(max_pool))
    
    channel_attention = Activation('sigmoid')(Add()([avg_out, max_out]))
    channel_attention = Reshape((1, channel))(channel_attention)
    
    refined_feature = multiply([input_feature, channel_attention])
    
    avg_pool_spatial = ops.mean(refined_feature, axis=-1, keepdims=True)
    max_pool_spatial = ops.max(refined_feature, axis=-1, keepdims=True)
    
    spatial_concat = concatenate([avg_pool_spatial, max_pool_spatial], axis=-1)
    spatial_attention = Conv1D(1, kernel_size=7, padding='same', activation='sigmoid')(spatial_concat)
    
    return multiply([refined_feature, spatial_attention])


def WIDA(input_tensor, filters):
    branch_filters = filters 

    branch_pool = AveragePooling1D(3, strides=1, padding='same')(input_tensor)
    branch_pool = Conv1D(branch_filters, 1, padding='same', use_bias=False)(branch_pool)
    branch_pool = BatchNormalization()(branch_pool)
    branch_pool = Activation('elu')(branch_pool)

    branch1x1 = Conv1D(branch_filters, 1, padding='same', use_bias=False)(input_tensor)
    branch1x1 = BatchNormalization()(branch1x1)
    branch1x1 = Activation('elu')(branch1x1)


    branch_dilated_mid = Conv1D(branch_filters, 3, padding='same', 
                                dilation_rate=2, use_bias=False)(input_tensor)
    branch_dilated_mid = BatchNormalization()(branch_dilated_mid)
    branch_dilated_mid = Activation('elu')(branch_dilated_mid)


    branch_dilated_long = Conv1D(branch_filters, 3, padding='same', 
                                 dilation_rate=4, use_bias=False)(input_tensor)
    branch_dilated_long = BatchNormalization()(branch_dilated_long)
    branch_dilated_long = Activation('elu')(branch_dilated_long)


    branch_wt = soft_wavelet_refinement(input_tensor, branch_filters)

    output = concatenate([branch_pool, branch1x1, branch_dilated_mid, branch_dilated_long, branch_wt], axis=-1)

    output = cbam_block_1d(output)
    
    return output

def contrast_enhancement_block(x):
    x_2d = Lambda(lambda x: tf.reshape(x, [-1, 8, 16, 1]))(x)
    local_max = layers.MaxPooling2D(pool_size=(2, 2), strides=1, padding='same')(x_2d)
    enhancement = layers.Conv2D(1, (1, 1), activation='sigmoid')(local_max - x_2d)
    refined = x_2d * (1 + 0.1 * enhancement) # 给予 10% 的局部增益
    return layers.Flatten()(refined)

def BAND(input_shape, output_shape):
    input_layer = tf.keras.Input(shape=input_shape)
    x = input_layer

    x = WIDA(input_layer, 64) 

  
    x = WIDA(x, 128)


    seq_len = x.shape[1]
    embed_dim = x.shape[-1]
    positions = tf.range(start=0, limit=seq_len, delta=1)
    pos_encoding = Embedding(input_dim=seq_len, output_dim=embed_dim, name="pos_enc")(positions)
    x = x + pos_encoding
    x = Dropout(0.1)(x)

    x = bidirectional_mamba_block(x, d_model=512)
  
    x = conformer_block(x, head_size=128, num_heads=4)

    x = bidirectional_mamba_block(x, d_model=256)

    print('mamba_output',x.shape)
    x = CrossModalBridge(num_heads=4)(x)
    transformer_output = x
    

  

    trend_path = layers.GlobalAveragePooling1D()(x) 
    trend_path = layers.Dense(output_shape, activation='linear')(trend_path) 
  

    x_2d = layers.Reshape((9, 16, 16))(x)

    x_2d = layers.Conv2D(32, (1, 1), padding='same', activation='swish')(x_2d)
  
    x_2d = layers.Conv2D(32, (2, 1), strides=(1, 1), padding='valid', activation='swish')(x_2d) # (None, 8, 16, 32)
    

    main_out_2d = layers.Conv2D(1, (3, 3), padding='same', activation='linear')(x_2d)
    main_out_raw = layers.Flatten()(main_out_2d)
    
    main_out = layers.Add(name='main_spectrogram')([main_out_raw, 0.1 * trend_path])

    residual_2d = unet_post_net_128_v2(layers.Reshape((8, 16, 1))(main_out), transformer_output, output_shape)
    residual_2d = layers.Reshape((8, 16, 1))(residual_2d)

    main_ref = main_out # 直接使用线性输出
    res_ref = contrast_enhancement_block(residual_2d) # 仅对残差部分做增强
    
    output_layer_2d = layers.Add()([main_ref, res_ref])

    output_layer = layers.Flatten(name='final_output')(output_layer_2d)

    print('output_layer',output_layer.shape)
    print('my model')
    
    model = tf.keras.Model(inputs=input_layer, outputs= output_layer)
    return model


