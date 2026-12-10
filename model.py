from transformers import PretrainedConfig
class ModelConfig(PretrainedConfig):
    model_type = "Basetao"
    def _init_(
            self,
            dim:int=768,#model weidu
            n_layers:int=12,#transformer cengshu
            n_heads:int = 16,#attention jizhi toushu
            n_kv_heads:int=8,#键值头数量
            vocab_size:int=None,#隐藏层维度
            multiple_of:int=64,
            norm_eps:float=1e-5,#归一化层的eps
            max_seq_len:int=512,#最大序列长度
            dropout:float=1e-5,#归一化层的eps
            max_seq_len_kv:int=512,#最大序列长度
            dropout:float=0.0#dropout概率
            flash_attn:bool=True,#是否使用Flash attention
            **kwargs,
               ):