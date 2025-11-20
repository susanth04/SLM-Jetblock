"""Quick CUDA/GPU availability test"""
import torch

print("=" * 60)
print("CUDA/GPU Availability Test")
print("=" * 60)

# Check if CUDA is available
cuda_available = torch.cuda.is_available()
print(f"\nCUDA Available: {cuda_available}")

if cuda_available:
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"\nNumber of GPUs: {torch.cuda.device_count()}")
    
    for i in range(torch.cuda.device_count()):
        print(f"\nGPU {i}:")
        print(f"  Name: {torch.cuda.get_device_name(i)}")
        print(f"  Total Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
        print(f"  Compute Capability: {torch.cuda.get_device_properties(i).major}.{torch.cuda.get_device_properties(i).minor}")
    
    # Test a simple operation on GPU
    print("\nTesting GPU operation...")
    try:
        x = torch.randn(1000, 1000).cuda()
        y = torch.randn(1000, 1000).cuda()
        z = x @ y
        print("✓ GPU computation successful!")
        print(f"  Device: {z.device}")
    except Exception as e:
        print(f"✗ GPU computation failed: {e}")
else:
    print("\n⚠️  No GPU detected. Running on CPU.")
    print(f"PyTorch Version: {torch.__version__}")

print("\n" + "=" * 60)
