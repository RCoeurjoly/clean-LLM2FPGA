func.func private @layer_norm(!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[64],f32>, !torch.vtensor<[64],f32>, !torch.float) -> !torch.vtensor<[1,1,64],f32>
func.func private @softmax(!torch.vtensor<[1,16,1,32],f32>) -> !torch.vtensor<[1,16,1,32],f32>
