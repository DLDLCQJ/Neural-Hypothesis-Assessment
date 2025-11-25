class Config:

    def __init__(self):
        self.pretrain_batch_size = 32
        self.batch_size = 32
        self.num_workers = 4
        self.num_classes = 1
        self.projection_dim = 256
        self.hidden_dim = 4096
        self.o_dim = 64
        self.img_size =128
        self.input_dim = [8,1,128,128,128] #jacobian:181*217*181
        self.num_heads = 12
        self.mlp_dim = 3072
        self.encoder_hidden_size = 768
        self.decoder_hidden_size = 576
        self.decoder_num_heads = 16
        self.num_decoder_layers =8
        self.num_encoder_layers =12
        self.decoder_mlp_dim = 1536
        self.pretrain_meta_dim = 7
        self.meta_dim = 12 
        self.pool_dim = 2
        self.nb_epochs_per_saving = 1
        self.pin_mem = True
        self.pretrain_epochs = 100
        #self.task_pretrain_epochs = 100   
        self.finetune_epochs = 100 
        self.norm_type = 'minmax' #'demean_std' 'minmax'
        self.base_seed = 123 
        self.dropout_rate = 0.5
        self.prob = 0.5
        ##model_name: [ResNet, MobileNet, DenseNet, VGG, Unet]
        ## model depth: ResNet:[18, 34, 50, 101, 152, 200], DenseNet:[121, 169, 201, 264], VGG:[1,2,3,4]
        self.model_name = 'MobileNet'
        self.model_depth = 201
        self.mask_ratio = 0.75
        self.patch_size= 16
        ## Pretraining
        self.ssl_type = 'BYOL' #BYOL, SimSiam,(SimCLR), BarlowTwins, MoCo, MAE, MUNET, MAEViT
        self.run_pretrain = True
        self.ssl_val = True
        self.run_finetune = True
        self.frozen = False
        self.occlusion = False
        self.mapping = False
        # Hyperparameters for y-Aware InfoNCE Loss
        self.sigma = 5 
        self.temperature = 0.1 
        # Optimizer
        self.optim_type = 'adamw'
        self.lr_p = 1e-4
        self.lr_c = 1e-4
        self.lr_a = 1e-4
        # Scheduler 
        # lr_scheduler_type:[linear, cosine_annealing, cosine_annealing_warm_restarts, reduce_on_plateau]
        # self.lr_scheduler_type = 'linear'
        self.gamma_scheduler = 0.1
        self.step_size_scheduler = 10
        #self.lr_scheduler_warmup_ratio = 0.1
        self.weight_decay = 0.05
        self.warmup_epochs = 0
        self.scaling_factor =15
        self.momentum = 0.9
        # patience
        self.pretrain_patience = 20
        self.finetune_patience =20
        ##
        self.edge_map_weight =0.01
        self.perceptual_weight = 0.01
        ## cbp
        self.reinitial = 'cbp' #cbp
        self.betas = (0.9,0.999)
        self.init = 'kaiming'
        self.decay_rate = 0.99
        self.util_type = 'contribution'
        self.replacement_rate = 0.01 
        self.maturity_threshold = 100  
        # Augmentation:['flip', 'blur', 'noise', 'resized_crop','affine', 'ghosting', 'motion', 'spike','biasfield', 'swap'])
        # self.da=['flip', 'blur', 'noise', 'resized_crop','affine', 'ghosting', 'motion', 'spike','biasfield', 'swap']                                                                                                                       
  
    def to_dict(self):
        """Convert Config instance to dictionary"""
        return self.__dict__.copy()