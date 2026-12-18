using Aimmy2.Class;
using Microsoft.ML.OnnxRuntime;
using Other;
using System.IO;
using System.Windows;

namespace Aimmy2.AILogic
{
    internal static class OnnxModelSessionFactory
    {
        private static SessionOptions CreateDefaultOptions(string provider)
        {
            return new SessionOptions
            {
                EnableCpuMemArena = true,
                EnableMemoryPattern = false,
                GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
                ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
                InterOpNumThreads = 1,
                IntraOpNumThreads = provider == "CPU" ? 4 : 1
            };
        }

        internal static OnnxModelLoadResult Load(string modelPath, bool useGpu,
            int imageSize = 0, IReadOnlyDictionary<string, NodeMetadata>? sourceInputs = null)
        {
            string provider = useGpu && Dictionary.dropdownState.TryGetValue("Execution Provider", out var ep)
                ? ep?.ToString() ?? "CUDA"
                : "CPU";

            InferenceSession? session = null;
            try
            {
                // For TensorRT, peek input metadata on CPU first (~50ms) so we don't compile
                // a dynamic TensorRT engine twice before applying InputOverrides.
                if (sourceInputs == null)
                {
                    if (provider == "TensorRT")
                    {
                        using var probe = OpenSession("CPU");
                        sourceInputs = probe.InputMetadata;
                    }
                    else
                    {
                        session = OpenSession(provider);
                        sourceInputs = session.InputMetadata;
                    }
                }

                if (provider != "CPU" && imageSize > 0 && sourceInputs.Count == 1 &&
                    InputOverrides(sourceInputs.First().Value, imageSize) is { Count: > 0 } dimensions)
                {
                    try
                    {
                        var specialized = OpenSession(provider, dimensions);
                        session?.Dispose();
                        session = specialized;
                    }
                    catch (OnnxRuntimeException ex)
                    {
                        LogManager.Log(LogManager.LogLevel.Warning,
                            $"Could not specialize {provider} for {imageSize}px. Using dynamic shapes: {ex.Message}");
                    }
                }

                session ??= OpenSession(provider);
                var result = new OnnxModelLoadResult(session, new List<string>(session.OutputMetadata.Keys), sourceInputs);
                session = null;
                return result;
            }
            catch (OnnxRuntimeException ex) when (useGpu)
            {
                ShowMissingDependencyHelp(ex);
                throw;
            }
            finally
            {
                session?.Dispose();
            }

            InferenceSession OpenSession(string activeProvider, Dictionary<string, long>? dimensions = null)
            {
                using var options = CreateDefaultOptions(activeProvider);
                if (dimensions != null)
                {
                    foreach (var (name, value) in dimensions)
                        options.AddFreeDimensionOverrideByName(name, value);
                }

                switch (activeProvider)
                {
                    case "TensorRT":
                    {
                        Directory.CreateDirectory("bin/tensorrt_cache");
                        using var tensorrtOptions = new OrtTensorRTProviderOptions();
                        tensorrtOptions.UpdateOptions(new Dictionary<string, string>
                        {
                            { "device_id", "0" },
                            { "trt_fp16_enable", "1" },
                            { "trt_engine_cache_enable", "1" },
                            { "trt_engine_cache_path", "bin/tensorrt_cache" }
                        });
                        LogManager.Log(LogManager.LogLevel.Info,
                            "Loading model with TensorRT, expect long model load time on first run.", true, 15000);
                        options.AppendExecutionProvider_Tensorrt(tensorrtOptions);
                        return new InferenceSession(modelPath, options);
                    }
                    case "CUDA":
                    {
                        using var cudaOptions = new OrtCUDAProviderOptions();
                        cudaOptions.UpdateOptions(new Dictionary<string, string>
                        {
                            { "device_id", "0" },
                            { "arena_extend_strategy", "kNextPowerOfTwo" },
                            { "do_copy_in_default_stream", "1" }
                        });
                        LogManager.Log(LogManager.LogLevel.Info, "Loading model with CUDA execution provider.", false);
                        options.AppendExecutionProvider_CUDA(cudaOptions);
                        return new InferenceSession(modelPath, options);
                    }
                    default:
                    {
                        LogManager.Log(LogManager.LogLevel.Info, "Loading model with CPU execution provider.", false);
                        options.AppendExecutionProvider_CPU();
                        return new InferenceSession(modelPath, options);
                    }
                }
            }
        }

        private static void ShowMissingDependencyHelp(OnnxRuntimeException ex)
        {
            string? message = null, title = null;

            bool hasTensorRTError = ex.Message.Contains("TensorRT execution provider is not enabled in this build") ||
                                    (ex.Message.Contains("LoadLibrary failed with error 126") && ex.Message.Contains("onnxruntime_providers_tensorrt.dll"));

            bool hasCUDAError = ex.Message.Contains("CUDA execution provider is not enabled in this build") ||
                                (ex.Message.Contains("LoadLibrary failed with error 126") && ex.Message.Contains("onnxruntime_providers_cuda.dll"));

            if (hasTensorRTError)
            {
                if (RequirementsManager.IsTensorRTInstalled())
                {
                    message = "TensorRT has been found by Aimmy, but not by ONNX. Please check your configuration.\nHint: Check CUDNN and your CUDA, and install dependencies to PATH correctly.";
                    title = "Configuration Error";
                }
                else
                {
                    message = "TensorRT execution provider has not been found on your build. Please check your configuration.\nHint: Download TensorRT 10.3.x and install the LIB folder to PATH.";
                    title = "TensorRT Error";
                }
            }
            else if (hasCUDAError)
            {
                if (RequirementsManager.IsCUDAInstalled() && RequirementsManager.IsCUDNNInstalled())
                {
                    message = "CUDA & CUDNN have been found by Aimmy, but not by ONNX. Please check your configuration.\nHint: Check CUDNN and your CUDA installations, path, etc. PATH directories should point directly towards the DLLs.";
                    title = "Configuration Error";
                }
                else
                {
                    message = "CUDA execution provider has not been found on your build. Please check your configuration.\nHint: Download CUDA 12.x. Then install CUDNN 9.x to your PATH (or install the DLL included with Aimmy).";
                    title = "CUDA Error";
                }
            }

            if (message != null)
            {
                MessageBox.Show(message, title!, MessageBoxButton.OK, MessageBoxImage.Error);
                LogManager.Log(LogManager.LogLevel.Error, message);
            }
        }

        private static Dictionary<string, long>? InputOverrides(NodeMetadata input, int imageSize)
        {
            if (!input.IsTensor || input.Dimensions.Length != 4 || input.SymbolicDimensions.Length != 4) return null;
            ReadOnlySpan<int> expected = [1, 3, imageSize, imageSize];
            Dictionary<string, long>? dimensions = null;
            for (int axis = 0; axis < expected.Length; axis++)
            {
                int declared = input.Dimensions[axis];
                if (declared != -1)
                {
                    if (declared != expected[axis]) return null;
                    continue;
                }
                string name = input.SymbolicDimensions[axis];
                if (string.IsNullOrEmpty(name)) continue;
                dimensions ??= new(StringComparer.Ordinal);
                if (dimensions.TryGetValue(name, out long value) && value != expected[axis]) return null;
                dimensions[name] = expected[axis];
            }
            return dimensions;
        }
    }

    internal sealed record OnnxModelLoadResult(InferenceSession Session, List<string> OutputNames,
        IReadOnlyDictionary<string, NodeMetadata> SourceInputs);
}