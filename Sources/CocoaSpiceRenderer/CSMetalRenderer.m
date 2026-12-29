//
// Copyright © 2022 osy. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//

@import simd;
@import MetalKit;
@import MetalFX;
@import os.log;

#import "CSMetalRenderer.h"
#import "CSRenderSource.h"
#import "CSRenderer.h"

// Header shared between C code here, which executes Metal API commands, and .metal files, which
//   uses these types as inputs to the shaders
#import "CSShaderTypes.h"
#import "CSUpscaleRAVU.h"

NS_ASSUME_NONNULL_BEGIN

/// Helper class to retain fields from a renderer source
@interface _CSRendererSourceData : NSObject<CSRenderSource>

@property (nonatomic, readonly) CGPoint offset;
@property (nonatomic, readonly) id<MTLBuffer> vertices;
@property (nonatomic, readonly) NSUInteger numVertices;
@property (nonatomic, readonly) id<MTLTexture> texture;
@property (nonatomic, readonly) BOOL hasAlpha;
@property (nonatomic, readonly) BOOL isInverted;
@property (nonatomic, readonly) BOOL isVisible;
@property (nonatomic, strong, readonly) _CSRendererSourceData *cursorSource;

- (instancetype)init NS_UNAVAILABLE;
- (nullable instancetype)initWithRenderSource:(id<CSRenderSource>)renderSource device:(id<MTLDevice>)device;
- (nullable instancetype)initWithRenderSource:(id<CSRenderSource>)renderSource atOffset:(CGPoint)offset device:(id<MTLDevice>)device NS_DESIGNATED_INITIALIZER;

@end

NS_ASSUME_NONNULL_END

@implementation _CSRendererSourceData

/// Retain a copy of the render source data
/// - Parameter renderSource: Render source to read from
- (nullable instancetype)initWithRenderSource:(id<CSRenderSource>)renderSource {
    return [self initWithRenderSource:renderSource atOffset:CGPointZero];
}

/// Retain a copy of the render source data
/// - Parameters:
///   - renderSource: Render source to read from
///   - offset: Offset to add to `viewportOrigin`, can be zero
- (nullable instancetype)initWithRenderSource:(id<CSRenderSource>)renderSource atOffset:(CGPoint)offset {
    id<CSRenderSource> cursorSource = renderSource.cursorSource;
    if (self = [super init]) {
        _offset = CGPointMake(renderSource.offset.x +
                              offset.x,
                              renderSource.offset.y +
                              offset.y);
        _vertices = renderSource.vertices;
        _numVertices = renderSource.numVertices;
        _texture = renderSource.texture;
        _hasAlpha = renderSource.hasAlpha;
        _isInverted = renderSource.isInverted;
        _isVisible = renderSource.isVisible;
        if (!_vertices || !_texture) {
            return nil;
        }
        if (cursorSource) {
            _cursorSource = [[_CSRendererSourceData alloc] initWithRenderSource:cursorSource
                                                                       atOffset:renderSource.offset];
        }
    }
    return self;
}

@end

@interface CSMetalRenderer ()

// Thses must only be accessed by main thread
@property (nonatomic, nullable) const _CSRendererSourceData *renderSourceData;
@property (nonatomic, assign) vector_uint2 renderViewportSize;
@property (nonatomic) id<MTLSamplerState> renderSampler;
@property (nonatomic) CGPoint renderViewportOrigin;
@property (nonatomic) CGFloat renderViewportScale;
@property (nonatomic) BOOL renderNeedsUpdate;
@property (nonatomic, readonly) NSMutableArray<completionCallback_t> *renderCompletions;

@end

// Main class performing the rendering
@implementation CSMetalRenderer
{
    // The device (aka GPU) we're using to render
    id<MTLDevice> _device;

    // Our render pipeline composed of our vertex and fragment shaders in the .metal shader file
    id<MTLRenderPipelineState> _pipelineState;

    // The command Queue from which we'll obtain command buffers
    id<MTLCommandQueue> _commandQueue;

    // UTM fork: MetalFX spatial upscaling (id: the type is iOS 16+)
    id _mfxScaler;
    id<MTLTexture> _mfxOutput;
    NSUInteger _mfxInW, _mfxInH, _mfxOutW, _mfxOutH;
    MTLPixelFormat _mfxFormat;
    BOOL _mfxFailed;
    BOOL _mfxConfigured;

    // UTM fork: shader upscalers (CSUpscale.metal)
    id<MTLLibrary> _library;
    NSMutableDictionary<NSString *, id<MTLRenderPipelineState>> *_upPipelines;
    id<MTLTexture> _upLuma, _upInt, _upLumaOut, _upOut, _ravuLUT;
    BOOL _upFailed;
    NSString *_upLastPath;
}

@synthesize device = _device;
@synthesize commandQueue = _commandQueue;
@synthesize viewportOrigin = _viewportOrigin;
@synthesize viewportScale = _viewportScale;
@synthesize upscaler = _upscaler;

- (BOOL)metalFXUpscaling {
    return _upscaler == CSMetalRendererUpscalerMetalFX;
}

- (void)setMetalFXUpscaling:(BOOL)metalFXUpscaling {
    _upscaler = metalFXUpscaling ? CSMetalRendererUpscalerMetalFX : CSMetalRendererUpscalerNone;
}

/// Initialize with the MetalKit view from which we'll obtain our Metal device
- (nonnull instancetype)initWithMetalKitView:(nonnull MTKView *)mtkView
{
    self = [super init];
    if(self)
    {
        NSError *error = NULL;
        
        _device = mtkView.device;
        [self _setViewportCGSize:mtkView.drawableSize];
        _renderCompletions = [NSMutableArray array];
        _viewportScale = 1.0f;
        _renderViewportScale = 1.0f;

        /// Create our render pipeline
        
        // Load all the shader files with a .metal file extension in the project
        // FIXME: on Swift we have `Bundle.module` generated by SPM but it doesn't appear to be the case for Obj-C
        NSURL *modulePath = [NSBundle.mainBundle.resourceURL URLByAppendingPathComponent:@"CocoaSpice_CocoaSpiceRenderer.bundle"];
        NSBundle *bundle = [NSBundle bundleWithURL:modulePath];
        id<MTLLibrary> defaultLibrary = [_device newDefaultLibraryWithBundle:bundle error:&error];
        NSAssert(defaultLibrary, @"Failed to get library from bundle: %@", error);
        _library = defaultLibrary;
        _upPipelines = [NSMutableDictionary dictionary];

        // Load the vertex function from the library
        id<MTLFunction> vertexFunction = [defaultLibrary newFunctionWithName:@"vertexShader"];

        // Load the fragment function from the library
        id<MTLFunction> fragmentFunction = [defaultLibrary newFunctionWithName:@"samplingShader"];

        // Set up a descriptor for creating a pipeline state object
        MTLRenderPipelineDescriptor *pipelineStateDescriptor = [[MTLRenderPipelineDescriptor alloc] init];
        pipelineStateDescriptor.label = @"Renderer Pipeline";
        pipelineStateDescriptor.vertexFunction = vertexFunction;
        pipelineStateDescriptor.fragmentFunction = fragmentFunction;
        pipelineStateDescriptor.colorAttachments[0].pixelFormat = mtkView.colorPixelFormat;
        pipelineStateDescriptor.colorAttachments[0].blendingEnabled = YES;
        pipelineStateDescriptor.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
        pipelineStateDescriptor.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
        pipelineStateDescriptor.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        pipelineStateDescriptor.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        pipelineStateDescriptor.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        pipelineStateDescriptor.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
        pipelineStateDescriptor.depthAttachmentPixelFormat = mtkView.depthStencilPixelFormat;
        pipelineStateDescriptor.vertexBuffers[CSRenderVertexInputIndexVertices].mutability = MTLMutabilityImmutable;

        _pipelineState = [_device newRenderPipelineStateWithDescriptor:pipelineStateDescriptor
                                                                 error:&error];
        NSAssert(_pipelineState, @"Failed to create pipeline state to render to texture: %@", error);

        // Create the command queue
        _commandQueue = [_device newCommandQueue];

        // Sampler
        [self _initializeUpscaler:MTLSamplerMinMagFilterLinear downscaler:MTLSamplerMinMagFilterLinear];
    }

    return self;
}

- (void)_initializeUpscaler:(MTLSamplerMinMagFilter)upscaler downscaler:(MTLSamplerMinMagFilter)downscaler {
    MTLSamplerDescriptor *samplerDescriptor = [MTLSamplerDescriptor new];
    samplerDescriptor.minFilter = downscaler;
    samplerDescriptor.magFilter = upscaler;

    _renderSampler = [_device newSamplerStateWithDescriptor:samplerDescriptor];
}

/// Scalers from VM settings
- (void)changeUpscaler:(MTLSamplerMinMagFilter)upscaler downscaler:(MTLSamplerMinMagFilter)downscaler {
    dispatch_async(dispatch_get_main_queue(), ^{
        [self _initializeUpscaler:upscaler downscaler:downscaler];
    });
}

- (void)_setViewportCGSize:(CGSize)size {
    vector_uint2 viewportSize;

    viewportSize.x = size.width;
    viewportSize.y = size.height;
    _renderViewportSize = viewportSize;
}

/// Called whenever view changes orientation or is resized
- (void)mtkView:(nonnull MTKView *)view drawableSizeWillChange:(CGSize)size {
    // Save the size of the drawable as we'll pass these
    //   values to our vertex shader when we draw
    [self _setViewportCGSize:size];
}

- (void)setViewportOrigin:(CGPoint)viewportOrigin {
    if (!CGPointEqualToPoint(_viewportOrigin, viewportOrigin)) {
        _viewportOrigin = viewportOrigin;
        dispatch_async(dispatch_get_main_queue(), ^{
            self.renderViewportOrigin = viewportOrigin;
            self.renderNeedsUpdate = YES;
        });
    }
}

- (void)setViewportScale:(CGFloat)viewportScale {
    if (_viewportScale != viewportScale) {
        _viewportScale = viewportScale;
        dispatch_async(dispatch_get_main_queue(), ^{
            self.renderViewportScale = viewportScale;
            self.renderNeedsUpdate = YES;
        });
    }
}

/// Must be called from main thread
- (void)_addDrawCompletion:(completionCallback_t)completion {
    [self.renderCompletions addObject:completion];
}

/// Must be called from main thread
- (void)_completeDraw {
    for (completionCallback_t completion in _renderCompletions) {
        completion();
    }
    [self.renderCompletions removeAllObjects];
}

/// Create a translation+scale matrix
static matrix_float4x4 matrix_scale_translate(CGFloat scale, CGPoint translate)
{
    matrix_float4x4 m = {
        .columns[0] = {
            scale,
            0,
            0,
            0
        },
        .columns[1] = {
            0,
            scale,
            0,
            0
        },
        .columns[2] = {
            0,
            0,
            1,
            0
        },
        .columns[3] = {
            translate.x,
            -translate.y, // y flipped
            0,
            1
        }
        
    };
    return m;
}

/// Called whenever the view needs to render a frame
- (void)drawInMTKView:(nonnull MTKView *)view
{
    // Obtain a renderPassDescriptor generated from the view's drawable textures
    MTLRenderPassDescriptor *renderPassDescriptor = view.currentRenderPassDescriptor;
    id<CAMetalDrawable> currentDrawable = view.currentDrawable;

    if (renderPassDescriptor == nil || currentDrawable == nil) {
        return;
    }

    const _CSRendererSourceData *sourceData = self.renderSourceData;

    if (!self.renderNeedsUpdate || !sourceData.isVisible) {
        [self _completeDraw];
        return;
    }

    // Consume the flag: every content change re-sets it via
    // invalidateRenderSource:, so without this the view keeps re-rendering
    // an unchanged frame on every vsync forever.
    self.renderNeedsUpdate = NO;

    // synchronize with rendererQueue in order to access currentCommandBuffer
    id<MTLCommandBuffer> commandBuffer = [_commandQueue commandBuffer];
    commandBuffer.label = @"Draw Frame";

    id<MTLTexture> upscaled = nil;
    switch (self.upscaler) {
    case CSMetalRendererUpscalerMetalFX:
        if (@available(iOS 16.0, macOS 13.0, *)) {
            upscaled = [self _metalFXUpscale:sourceData.texture
                                       scale:self.renderViewportScale
                               commandBuffer:commandBuffer];
        }
        break;
    case CSMetalRendererUpscalerLanczos:
    case CSMetalRendererUpscalerRAVU:
        upscaled = [self _shaderUpscale:sourceData.texture
                                   mode:self.upscaler
                                  scale:self.renderViewportScale
                          commandBuffer:commandBuffer];
        break;
    default:
        break;
    }

    [self _renderCommand:commandBuffer
              drawSource:sourceData
             mainTexture:upscaled
          viewportOrigin:self.renderViewportOrigin
           viewportScale:self.renderViewportScale
            viewportSize:self.renderViewportSize
                 sampler:self.renderSampler
    renderPassDescriptor:renderPassDescriptor];

    [commandBuffer presentDrawable:currentDrawable];

    [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer> commandBuffer) {
        dispatch_async(dispatch_get_main_queue(), ^{
            [self _completeDraw];
        });
    }];

    // Finalize rendering here & push the command buffer to the GPU
    [commandBuffer commit];
}

- (void)renderSouce:(id<CSRenderSource>)renderSource
         copyBuffer:(id<MTLBuffer>)sourceBuffer
             region:(MTLRegion)region
       sourceOffset:(NSUInteger)sourceOffset
  sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
         completion:(nullable completionCallback_t)completion {

    _CSRendererSourceData *sourceData = [[_CSRendererSourceData alloc] initWithRenderSource:renderSource];

    if (!sourceData) {
        if (completion) {
            completion();
        }
        return;
    }

    id<MTLCommandBuffer> commandBuffer = [_commandQueue commandBuffer];
    commandBuffer.label = @"Blit Command Buffer";
    id<MTLBlitCommandEncoder> blitEncoder = [commandBuffer blitCommandEncoder];
    blitEncoder.label = @"Renderer Canvas Updates";

    [blitEncoder copyFromBuffer:sourceBuffer
                   sourceOffset:sourceOffset
              sourceBytesPerRow:sourceBytesPerRow
            sourceBytesPerImage:0
                     sourceSize:region.size
                      toTexture:sourceData.texture
               destinationSlice:0
               destinationLevel:0
              destinationOrigin:region.origin];

    [blitEncoder endEncoding];

    [commandBuffer commit];

    dispatch_async(dispatch_get_main_queue(), ^{
        if (completion) {
            [self _addDrawCompletion:completion];
        }
        self.renderSourceData = sourceData;
        self.renderNeedsUpdate = YES;
    });
}

- (void)invalidateRenderSource:(id<CSRenderSource>)renderSource
                withCompletion:(nullable completionCallback_t)completion {
    _CSRendererSourceData *sourceData = [[_CSRendererSourceData alloc] initWithRenderSource:renderSource];
    if (!sourceData || !sourceData.isVisible) {
        if (completion) {
            completion();
        }
        return;
    }

    dispatch_async(dispatch_get_main_queue(), ^{
        if (completion) {
            [self _addDrawCompletion:completion];
        }
        self.renderSourceData = sourceData;
        self.renderNeedsUpdate = YES;
    });
}

- (void)disableRender {
    dispatch_async(dispatch_get_main_queue(), ^{
        self.renderSourceData = nil;
        self.renderNeedsUpdate = NO;
    });
}

/// UTM fork: shader upscalers.  Lanczos-3 with anti-ringing at any scale; RAVU
/// (mpv-prescalers, trained for exactly 2x, good on text and thin strokes) on
/// the luma of an exact 2x upscale, falling back to Lanczos otherwise.  The
/// result is the size the image covers on screen, so the draw that follows
/// samples it about 1:1.  Returns nil (draw the original) on any failure.
- (nullable id<MTLRenderPipelineState>)_upPipeline:(NSString *)fragment format:(MTLPixelFormat)format {
    NSString *key = [NSString stringWithFormat:@"%@/%lu", fragment, (unsigned long)format];
    id<MTLRenderPipelineState> pipeline = _upPipelines[key];
    if (pipeline) {
        return pipeline;
    }
    id<MTLFunction> vs = [_library newFunctionWithName:@"cs_upscale_vs"];
    id<MTLFunction> fs = [_library newFunctionWithName:fragment];
    if (!vs || !fs) {
        NSLog(@"utm-upscale: shader %@ missing", fragment);
        return nil;
    }
    MTLRenderPipelineDescriptor *desc = [[MTLRenderPipelineDescriptor alloc] init];
    desc.vertexFunction = vs;
    desc.fragmentFunction = fs;
    desc.colorAttachments[0].pixelFormat = format;
    NSError *error = nil;
    pipeline = [_device newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!pipeline) {
        NSLog(@"utm-upscale: pipeline %@ failed: %@", fragment, error);
        return nil;
    }
    _upPipelines[key] = pipeline;
    return pipeline;
}

- (nullable id<MTLTexture>)_upTexture:(id<MTLTexture> __strong *)slot
                                width:(NSUInteger)width
                               height:(NSUInteger)height
                               format:(MTLPixelFormat)format {
    id<MTLTexture> texture = *slot;
    if (texture && texture.width == width && texture.height == height && texture.pixelFormat == format) {
        return texture;
    }
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                    width:width
                                                                                   height:height
                                                                                mipmapped:NO];
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModePrivate;
    *slot = [_device newTextureWithDescriptor:desc];
    return *slot;
}

- (BOOL)_upPass:(id<MTLCommandBuffer>)commandBuffer
       fragment:(NSString *)fragment
         target:(id<MTLTexture>)target
         inputs:(NSArray<id<MTLTexture>> *)inputs {
    id<MTLRenderPipelineState> pipeline = [self _upPipeline:fragment format:target.pixelFormat];
    if (!pipeline || !target) {
        return NO;
    }
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> encoder = [commandBuffer renderCommandEncoderWithDescriptor:pass];
    encoder.label = fragment;
    [encoder setRenderPipelineState:pipeline];
    for (NSUInteger i = 0; i < inputs.count; i++) {
        [encoder setFragmentTexture:inputs[i] atIndex:i];
    }
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [encoder endEncoding];
    return YES;
}

- (nullable id<MTLTexture>)_ravuLUT {
    if (!_ravuLUT) {
        MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                        width:CSRAVU_ravu_lite_lut3_w
                                                                                       height:CSRAVU_ravu_lite_lut3_h
                                                                                    mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead;
        desc.storageMode = MTLStorageModeShared;
        _ravuLUT = [_device newTextureWithDescriptor:desc];
        [_ravuLUT replaceRegion:MTLRegionMake2D(0, 0, CSRAVU_ravu_lite_lut3_w, CSRAVU_ravu_lite_lut3_h)
                    mipmapLevel:0
                      withBytes:CSRAVU_ravu_lite_lut3_data
                    bytesPerRow:CSRAVU_ravu_lite_lut3_w * 8];
    }
    return _ravuLUT;
}

/// Log which path actually runs whenever it changes (RAVU needs an exact 2x)
- (void)_upNote:(NSString *)path from:(id<MTLTexture>)source to:(NSUInteger)w by:(NSUInteger)h scale:(CGFloat)scale {
    NSString *line = [NSString stringWithFormat:@"%@ %lux%lu -> %lux%lu (scale %.3f)", path,
                      (unsigned long)source.width, (unsigned long)source.height,
                      (unsigned long)w, (unsigned long)h, scale];
    if (![_upLastPath isEqualToString:line]) {
        _upLastPath = line;
        NSLog(@"utm-upscale: %@", line);
    }
}

- (nullable id<MTLTexture>)_shaderUpscale:(id<MTLTexture>)source
                                     mode:(NSInteger)mode
                                    scale:(CGFloat)scale
                            commandBuffer:(id<MTLCommandBuffer>)commandBuffer {
    if (_upFailed || !source || !(scale >= 1.2 && scale <= 4.0) || source.width == 0 || source.height == 0) {
        if (source && !_upFailed) {
            [self _upNote:@"none (scale outside 1.2-4)" from:source to:source.width by:source.height scale:scale];
        }
        return nil;
    }
    MTLPixelFormat format = source.pixelFormat;
    if (format != MTLPixelFormatBGRA8Unorm && format != MTLPixelFormatRGBA8Unorm) {
        return nil;
    }
    NSUInteger w = source.width, h = source.height;
    if (mode == CSMetalRendererUpscalerRAVU && fabs(scale - 2.0) < 0.05) {
        id<MTLTexture> lut = [self _ravuLUT];
        id<MTLTexture> luma = [self _upTexture:&_upLuma width:w height:h format:MTLPixelFormatR16Float];
        id<MTLTexture> inter = [self _upTexture:&_upInt width:w height:h format:MTLPixelFormatRGBA16Float];
        id<MTLTexture> lumaOut = [self _upTexture:&_upLumaOut width:w * 2 height:h * 2 format:MTLPixelFormatR16Float];
        id<MTLTexture> out = [self _upTexture:&_upOut width:w * 2 height:h * 2 format:format];
        if (lut && luma && inter && lumaOut && out &&
            [self _upPass:commandBuffer fragment:@"cs_upscale_luma" target:luma inputs:@[source]] &&
            [self _upPass:commandBuffer fragment:@(CSRAVU_passes[0].function) target:inter inputs:@[luma, lut]] &&
            [self _upPass:commandBuffer fragment:@(CSRAVU_passes[1].function) target:lumaOut inputs:@[luma, inter]] &&
            [self _upPass:commandBuffer fragment:@"cs_upscale_merge_luma" target:out inputs:@[source, lumaOut]]) {
            [self _upNote:@"RAVU" from:source to:w * 2 by:h * 2 scale:scale];
            return out;
        }
        NSLog(@"utm-upscale: RAVU unavailable, using Lanczos");
        _upFailed = YES;
        return nil;
    }
    NSUInteger outW = (NSUInteger)llround(w * scale), outH = (NSUInteger)llround(h * scale);
    if (outW == 0 || outH == 0 || outW > 8192 || outH > 8192) {
        return nil;
    }
    id<MTLTexture> out = [self _upTexture:&_upOut width:outW height:outH format:format];
    if (out && [self _upPass:commandBuffer fragment:@"cs_upscale_lanczos" target:out inputs:@[source]]) {
        [self _upNote:(mode == CSMetalRendererUpscalerRAVU ? @"Lanczos (not exactly 2x, RAVU idle)" : @"Lanczos")
                 from:source to:outW by:outH scale:scale];
        return out;
    }
    _upFailed = YES;
    return nil;
}

/// UTM fork: upscale `source` to the size it covers on screen with MetalFX,
/// so the draw that follows samples it roughly 1:1. The texture coordinates
/// are normalized, so the larger texture drops in for the original. Returns
/// nil (draw the original) whenever MetalFX cannot or need not be used.
- (nullable id<MTLTexture>)_metalFXUpscale:(id<MTLTexture>)source
                                     scale:(CGFloat)scale
                             commandBuffer:(id<MTLCommandBuffer>)commandBuffer API_AVAILABLE(ios(16.0), macos(13.0)) {
    // `!(a && b)` rather than `a || b`: a NaN scale (the view has no size yet
    // while the VM boots) fails every comparison and must not get through
    if (!source || !(scale >= 1.2 && scale <= 4.0) || source.width == 0 || source.height == 0) {
        return nil;
    }
    MTLPixelFormat format = source.pixelFormat;
    if (format != MTLPixelFormatBGRA8Unorm && format != MTLPixelFormatRGBA8Unorm &&
        format != MTLPixelFormatRGBA16Float) {
        return nil;
    }
    NSUInteger inW = source.width, inH = source.height;
    NSUInteger outW = (NSUInteger)llround(inW * scale), outH = (NSUInteger)llround(inH * scale);
    if (outW == 0 || outH == 0 || outW > 8192 || outH > 8192) {
        return nil;
    }
    if (!_mfxConfigured || _mfxInW != inW || _mfxInH != inH ||
        _mfxOutW != outW || _mfxOutH != outH || _mfxFormat != format) {
        _mfxScaler = nil;
        _mfxOutput = nil;
        _mfxInW = inW; _mfxInH = inH; _mfxOutW = outW; _mfxOutH = outH; _mfxFormat = format;
        _mfxFailed = NO;
        _mfxConfigured = YES;
        if ([MTLFXSpatialScalerDescriptor respondsToSelector:@selector(supportsDevice:)] &&
            ![MTLFXSpatialScalerDescriptor supportsDevice:_device]) {
            _mfxFailed = YES;
        }
        if (!_mfxFailed) {
            MTLFXSpatialScalerDescriptor *desc = [[MTLFXSpatialScalerDescriptor alloc] init];
            desc.inputWidth = inW;
            desc.inputHeight = inH;
            desc.outputWidth = outW;
            desc.outputHeight = outH;
            desc.colorTextureFormat = format;
            desc.outputTextureFormat = format;
            desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
            id<MTLFXSpatialScaler> scaler = [desc newSpatialScalerWithDevice:_device];
            if (scaler) {
                MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                              width:outW
                                                                                             height:outH
                                                                                          mipmapped:NO];
                td.usage = scaler.outputTextureUsage;
                td.storageMode = MTLStorageModePrivate;
                _mfxOutput = [_device newTextureWithDescriptor:td];
                _mfxScaler = _mfxOutput ? scaler : nil;
            }
            _mfxFailed = _mfxScaler == nil;
        }
        os_log(OS_LOG_DEFAULT, "utm-metalfx: %lux%lu -> %lux%lu %{public}s", (unsigned long)inW, (unsigned long)inH,
               (unsigned long)outW, (unsigned long)outH, _mfxFailed ? "unavailable, using the sampler" : "enabled");
    }
    if (_mfxFailed) {
        return nil;
    }
    id<MTLFXSpatialScaler> scaler = _mfxScaler;
    if ((source.usage & scaler.colorTextureUsage) != scaler.colorTextureUsage) {
        return nil;
    }
    scaler.colorTexture = source;
    scaler.inputContentWidth = inW;
    scaler.inputContentHeight = inH;
    scaler.outputTexture = _mfxOutput;
    [scaler encodeToCommandBuffer:commandBuffer];
    return _mfxOutput;
}

- (BOOL)_renderCommand:(id<MTLCommandBuffer>)commandBuffer
            drawSource:(id<CSRenderSource>)source
           mainTexture:(nullable id<MTLTexture>)mainTexture
        viewportOrigin:(CGPoint)viewportOrigin
         viewportScale:(CGFloat)viewportScale
          viewportSize:(vector_uint2)viewportSize
               sampler:(id<MTLSamplerState>)sampler
  renderPassDescriptor:(MTLRenderPassDescriptor *)renderPassDescriptor {
    id<MTLRenderCommandEncoder> renderEncoder =
        [commandBuffer renderCommandEncoderWithDescriptor:renderPassDescriptor];
    renderEncoder.label = @"View Presentation";

    [renderEncoder setRenderPipelineState:_pipelineState];

    NSAssert(source.isVisible, @"Screen should be visible at this point!");

    CGPoint origin = CGPointMake(viewportOrigin.x + source.offset.x * viewportScale,
                                 viewportOrigin.y + source.offset.y * viewportScale);

    [self _renderEncoder:renderEncoder
            drawAtOrigin:origin
                   scale:viewportScale
                vertices:source.vertices
            numVerticies:source.numVertices
                hasAlpha:source.hasAlpha
              isInverted:source.isInverted
                 texture:mainTexture ?: source.texture
            viewportSize:viewportSize
                 sampler:sampler];

    // Draw cursor
    if (source.cursorSource.isVisible) {
        CGPoint cursorOrigin = CGPointMake(viewportOrigin.x + (source.offset.x + source.cursorSource.offset.x) * viewportScale,
                                           viewportOrigin.y + (source.offset.y + source.cursorSource.offset.y) * viewportScale);
        // Next render the cursor
        [self _renderEncoder:renderEncoder
                drawAtOrigin:cursorOrigin
                       scale:viewportScale
                    vertices:source.cursorSource.vertices
                numVerticies:source.cursorSource.numVertices
                    hasAlpha:source.cursorSource.hasAlpha
                  isInverted:source.cursorSource.isInverted
                     texture:source.cursorSource.texture
                viewportSize:viewportSize
                     sampler:sampler];
    }

    [renderEncoder endEncoding];
}

- (void)_renderEncoder:(id<MTLRenderCommandEncoder>)renderEncoder
          drawAtOrigin:(CGPoint)origin
                 scale:(CGFloat)scale
              vertices:(id<MTLBuffer>)vertices
          numVerticies:(NSUInteger)numVerticies
              hasAlpha:(BOOL)hasAlpha
            isInverted:(BOOL)isInverted
               texture:(id<MTLTexture>)texture
          viewportSize:(vector_uint2)viewportSize
               sampler:(id<MTLSamplerState>)sampler {
    matrix_float4x4 transform = matrix_scale_translate(scale,
                                                       origin);

    [renderEncoder setVertexBuffer:vertices
                            offset:0
                          atIndex:CSRenderVertexInputIndexVertices];

    [renderEncoder setVertexBytes:&viewportSize
                           length:sizeof(viewportSize)
                          atIndex:CSRenderVertexInputIndexViewportSize];

    [renderEncoder setVertexBytes:&transform
                           length:sizeof(transform)
                          atIndex:CSRenderVertexInputIndexTransform];

    [renderEncoder setVertexBytes:&hasAlpha
                           length:sizeof(hasAlpha)
                          atIndex:CSRenderVertexInputIndexHasAlpha];
    
    // Set the texture object.  The CSRenderTextureIndexBaseColor enum value corresponds
    ///  to the 'colorMap' argument in our 'samplingShader' function because its
    //   texture attribute qualifier also uses CSRenderTextureIndexBaseColor for its index
    [renderEncoder setFragmentTexture:texture
                              atIndex:CSRenderTextureIndexBaseColor];
    
    [renderEncoder setFragmentSamplerState:sampler
                                   atIndex:CSRenderSamplerIndexTexture];
    
    [renderEncoder setFragmentBytes:&isInverted
                             length:sizeof(isInverted)
                            atIndex:CSRenderFragmentBufferIndexIsInverted];

    // Draw the vertices of our triangles
    [renderEncoder drawPrimitives:MTLPrimitiveTypeTriangle
                      vertexStart:0
                      vertexCount:numVerticies];
}

@end
