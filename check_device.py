#!/usr/bin/env python3
"""
Device Detection Utility for I-JEPA
Checks available devices and provides recommendations
"""

import torch
import sys
from pathlib import Path

def check_pytorch_version():
    """Check PyTorch version and MPS support"""
    print(f"PyTorch version: {torch.__version__}")
    
    # MPS support was added in PyTorch 1.12
    version_parts = torch.__version__.split('.')
    major, minor = int(version_parts[0]), int(version_parts[1].split('+')[0])
    
    if major > 1 or (major == 1 and minor >= 12):
        print("✅ PyTorch version supports MPS")
        return True
    else:
        print("❌ PyTorch version does not support MPS (requires 1.12+)")
        return False

def check_cuda():
    """Check CUDA availability"""
    print("\n" + "="*50)
    print("CUDA Check")
    print("="*50)
    
    if torch.cuda.is_available():
        print("✅ CUDA is available")
        print(f"   Device count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"   GPU {i}: {props.name}")
            print(f"           Memory: {props.total_memory / 1024**3:.1f} GB")
        return True
    else:
        print("❌ CUDA is not available")
        return False

def check_mps():
    """Check MPS (Metal Performance Shaders) availability"""
    print("\n" + "="*50)
    print("MPS (Apple Silicon) Check")
    print("="*50)
    
    if not hasattr(torch.backends, 'mps'):
        print("❌ MPS backend not available (PyTorch too old)")
        return False
    
    if torch.backends.mps.is_available():
        print("✅ MPS is available")
        print("   Apple Silicon GPU detected")
        
        # Test MPS functionality
        try:
            test_tensor = torch.randn(100, 100).to('mps')
            result = torch.matmul(test_tensor, test_tensor.T)
            print("✅ MPS operations working correctly")
            return True
        except Exception as e:
            print(f"❌ MPS test failed: {e}")
            return False
    else:
        print("❌ MPS is not available")
        if sys.platform == 'darwin':
            print("   Note: You're on macOS but MPS is not available.")
            print("   This might be due to:")
            print("   - Older macOS version (requires 12.3+)")
            print("   - Intel Mac (MPS requires Apple Silicon)")
            print("   - PyTorch built without MPS support")
        return False

def check_cpu():
    """Check CPU specifications"""
    print("\n" + "="*50)
    print("CPU Check")
    print("="*50)
    
    print("✅ CPU is always available")
    print(f"   Torch threads: {torch.get_num_threads()}")
    
    # Test CPU performance
    import time
    test_size = 1000
    start_time = time.time()
    test_tensor = torch.randn(test_size, test_size)
    result = torch.matmul(test_tensor, test_tensor.T)
    cpu_time = time.time() - start_time
    print(f"   CPU matmul test ({test_size}x{test_size}): {cpu_time:.3f}s")
    
    return True

def get_recommended_settings():
    """Get recommended training settings based on available devices"""
    print("\n" + "="*60)
    print("RECOMMENDED SETTINGS")
    print("="*60)
    
    has_cuda = torch.cuda.is_available()
    has_mps = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
    
    if has_cuda:
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print("🚀 Primary recommendation: CUDA")
        print(f"   Device: GPU with {gpu_memory:.1f} GB memory")
        if gpu_memory >= 8:
            print("   Suggested batch size: 128-256")
            print("   Can handle full-scale training")
        else:
            print("   Suggested batch size: 64-128")
            print("   Consider gradient accumulation for larger effective batch sizes")
        print("   Command: python train_ijepa.py --device cuda")
        
    elif has_mps:
        print("🍎 Primary recommendation: MPS (Apple Silicon)")
        print("   Device: Apple Silicon GPU")
        print("   Suggested batch size: 64-128")
        print("   Good performance for medium-scale training")
        print("   Command: python train_ijepa.py --device mps")
        
    else:
        print("💻 Primary recommendation: CPU")
        print("   Device: CPU only")
        print("   Suggested batch size: 16-32")
        print("   Consider using smaller model or fewer epochs")
        print("   Command: python train_ijepa.py --device cpu --batch_size 32")
    
    print("\n💡 Tips:")
    print("   - Start with the demo: python example_usage.py")
    print("   - Monitor memory usage during training")
    print("   - Use --wandb for experiment tracking")

def test_training_setup():
    """Test a minimal training setup"""
    print("\n" + "="*60)
    print("TRAINING SETUP TEST")
    print("="*60)
    
    try:
        from ijepa_model import IJEPAModel
        from masking import IJEPAMaskCollator
        
        print("✅ I-JEPA modules imported successfully")
        
        # Test model creation
        print("Testing model creation...")
        model = IJEPAModel(
            encoder_name='vit_base_patch32_224',
            predictor_depth=2,  # Smaller for testing
            predictor_embed_dim=256,
            use_pretrained=False  # Faster initialization
        )
        print("✅ Model created successfully")
        
        # Test device placement
        device = 'cuda' if torch.cuda.is_available() else 'mps' if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() else 'cpu'
        model = model.to(device)
        print(f"✅ Model moved to {device}")
        
        # Test forward pass
        batch_size = 2
        context_patches = torch.randn(batch_size, 5, 3, 32, 32).to(device)
        target_patches = torch.randn(batch_size, 3, 3, 32, 32).to(device)
        
        with torch.no_grad():
            pred_emb, target_emb = model(context_patches, target_patches)
        
        print(f"✅ Forward pass successful")
        print(f"   Predicted embeddings: {pred_emb.shape}")
        print(f"   Target embeddings: {target_emb.shape}")
        
        print("\n🎉 All tests passed! Ready for training.")
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("   Make sure you're in the correct directory and have installed requirements")
    except Exception as e:
        print(f"❌ Test failed: {e}")
        print("   This might indicate a compatibility issue")

def main():
    """Main function"""
    print("="*60)
    print(" " * 15 + "I-JEPA DEVICE CHECK")
    print("="*60)
    
    # Check PyTorch version
    mps_supported = check_pytorch_version()
    
    # Check available devices
    has_cuda = check_cuda()
    has_mps = check_mps() if mps_supported else False
    has_cpu = check_cpu()
    
    # Get recommendations
    get_recommended_settings()
    
    # Test training setup
    test_training_setup()
    
    print("\n" + "="*60)
    print("Device check complete!")
    print("="*60)

if __name__ == '__main__':
    main()