#include "deepseek4_image_prompt.h"
#include "common/image_prompt.h"
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace luce::vision;
constexpr int32_t marker=129264,vocab=129280;
static void check(bool value,const char * why) { if (!value) throw std::runtime_error(why); }
static ImagePatchInput small_image(uint16_t pixel=0) {
    ImagePatchInput image;
    image.plan={42,42,3,3,1,1,false};
    image.patches_bf16.assign(9*588,pixel);
    return image;
}
static void rejected(const PreparedImagePrompt & result,ImagePromptError expected) {
    check(!result && result.error==expected,"wrong failure category");
    check(result.tokens.empty() && result.images.empty() && !result.message.empty(),"nontransactional failure");
}
static void test_image_budget(const PreprocessConfig & recipe) {
    const DecodedRgb image{1, 1, {255, 0, 0}};
    const auto sample = preprocess_rgb(image.view(), 3, recipe);
    check(bool(sample), "tiny image preprocessing failed");
    const auto bytes = sample.image.patches_bf16.size() * sizeof(uint16_t);
    const auto count = sample.image.layout.types.size();
    ImagePreprocessBudget budget{2 * count, 2 * bytes};
    const auto first = preprocess_rgb(image.view(), 3, recipe, {}, &budget);
    check(first && budget.tokens == count && budget.patch_bytes == bytes, "incorrect first image charge");
    const auto next = first.image.layout.span.block_end + 2;
    ImageLayout layout;
    const auto & plan = first.image.plan;
    check(bool(build_image_layout(plan.aligner_rows, plan.aligner_cols, next, layout, recipe)),
          "second image layout failed");
    budget.tokens = layout.types.size() - 1;
    auto over = preprocess_rgb(image.view(), next, recipe, {}, &budget);
    check(over.status.code == PreprocessError::TokenBudgetExceeded && over.image.resized_rgb.empty() &&
          over.image.patches_bf16.empty() && budget.patch_bytes == bytes, "late token rejection");
    ++budget.tokens;
    --budget.patch_bytes;
    over = preprocess_rgb(image.view(), next, recipe, {}, &budget);
    check(over.status.code == PreprocessError::OutputTooLarge && over.image.resized_rgb.empty() &&
          over.image.patches_bf16.empty() && budget.tokens == layout.types.size(), "late patch rejection");
    ++budget.patch_bytes;
    check(preprocess_rgb(image.view(), next, recipe, {}, &budget) &&
          budget.tokens == 0 && budget.patch_bytes == 0, "exact second image fit rejected");
}

int main() {
    try {
        test_image_budget({});
        test_image_budget(v41_preprocess_config());
        auto image=small_image();
        auto text=prepare_image_prompt({1,2,42},{ });
        check(bool(text) && text.tokens==std::vector<int32_t>({1,2,42}) && text.images.empty(),"text path");
        const std::vector<ImageTokenType> body={ImageTokenType::Start,ImageTokenType::Image,
            ImageTokenType::Pad,ImageTokenType::Newline,ImageTokenType::Pad,ImageTokenType::End};
        for (uint64_t start=0;start<4;++start) {
            std::vector<int32_t> input(start,42); input.push_back(marker); input.push_back(7);
            auto result=prepare_image_prompt(input,{image});
            check(bool(result) && result.images.size()==1,"single image");
            const auto & layout=result.images[0].layout;
            std::vector<ImageTokenType> expected(3-start,ImageTokenType::Pad);
            expected.insert(expected.end(),body.begin(),body.end());
            check(layout.types==expected && layout.permutation==std::vector<int64_t>({0}),"source grounded tiny layout");
            check(layout.span.block_begin==start && layout.span.visible_begin==3 &&
                  layout.span.visible_end==9 && layout.span.block_end==9,"span residues");
            check(result.tokens.size()==10 && result.tokens.back()==7,"expanded count/text tail");
            for (size_t i=0;i<expected.size();++i)
                check(result.tokens[start+i]==vocab+static_cast<int32_t>(expected[i]),"generated IDs");
        }
        auto pair=prepare_image_prompt({marker,marker},{image,small_image(0x3f80)});
        check(bool(pair) && pair.tokens.size()==17 && pair.images[1].layout.span.block_begin==9 &&
              pair.images[1].layout.span.visible_begin==11 && pair.images[1].layout.span.block_end==17,"consecutive expanded positions");
        auto spaced=prepare_image_prompt({marker,55,marker,66},{image,image});
        check(bool(spaced) && spaced.images[1].layout.span.block_begin==10 && spaced.tokens[9]==55 &&
              spaced.tokens.back()==66,"text between images");
        check(pair.images[0].input.patches_bf16[0]==0 && pair.images[1].input.patches_bf16[0]==0x3f80,
              "each image keeps its own patches in request order");
        check(bool(prepare_image_prompt(std::vector<int32_t>(4,marker),std::vector<ImagePatchInput>(4,image))),"four-image boundary");
        rejected(prepare_image_prompt({marker},{}),ImagePromptError::MarkerCount);
        rejected(prepare_image_prompt({1},{image}),ImagePromptError::MarkerCount);
        rejected(prepare_image_prompt({marker,marker},{image}),ImagePromptError::MarkerCount);
        rejected(prepare_image_prompt({-1},{}),ImagePromptError::InvalidToken);
        for (int kind=0;kind<5;++kind) rejected(prepare_image_prompt({vocab+kind},{}),ImagePromptError::InvalidToken);
        rejected(prepare_image_prompt({marker},{image},{},{129279,marker}),ImagePromptError::InvalidContract);
        rejected(prepare_image_prompt({marker},{image},{},{vocab,marker-1}),ImagePromptError::InvalidContract);
        rejected(prepare_image_prompt(std::vector<int32_t>(luce::common::MAX_REQUEST_IMAGES+1,marker),std::vector<ImagePatchInput>(luce::common::MAX_REQUEST_IMAGES+1,image)),ImagePromptError::ImageCount);
        const size_t many_images=luce::common::MAX_REQUEST_IMAGES+4;
        ImagePromptLimits raised; raised.max_images=many_images;
        auto many_ok=prepare_image_prompt(std::vector<int32_t>(many_images,marker),std::vector<ImagePatchInput>(many_images,image),raised);
        check(bool(many_ok) && many_ok.images.size()==many_images,"raised max_images accepted");
        rejected(prepare_image_prompt(std::vector<int32_t>(many_images+1,marker),std::vector<ImagePatchInput>(many_images+1,image),raised),ImagePromptError::ImageCount);
        ImagePromptLimits unlimited; unlimited.max_images=0;
        auto unlimited_ok=prepare_image_prompt(std::vector<int32_t>(many_images,marker),std::vector<ImagePatchInput>(many_images,image),unlimited);
        check(bool(unlimited_ok) && unlimited_ok.images.size()==many_images,"unlimited max_images (0) accepted");
        auto bad=image; bad.plan.resized_width++;
        rejected(prepare_image_prompt({marker,marker},{image,bad}),ImagePromptError::InvalidPlan);
        bad=image; bad.plan.aligner_rows=2;
        rejected(prepare_image_prompt({marker},{bad}),ImagePromptError::InvalidPlan);
        bad=image; bad.plan.vit_rows=0;
        rejected(prepare_image_prompt({marker},{bad}),ImagePromptError::InvalidPlan);
        bad=image; bad.plan.vit_rows=std::numeric_limits<uint32_t>::max();
        rejected(prepare_image_prompt({marker},{bad}),ImagePromptError::InvalidPlan);
        bad=image; bad.plan={1008,672,48,72,16,24,false};
        rejected(prepare_image_prompt({marker},{bad}),ImagePromptError::InvalidPlan);
        bad=image; bad.patches_bf16.pop_back();
        rejected(prepare_image_prompt({marker},{bad}),ImagePromptError::InvalidPatches);
        for (uint16_t word : {uint16_t(0x3f81),uint16_t(0xbf81),uint16_t(0x7f80),uint16_t(0x7fc1)}) {
            bad=image; bad.patches_bf16[0]=word;
            rejected(prepare_image_prompt({marker},{bad}),ImagePromptError::InvalidPatches);
        }
        check(bool(prepare_image_prompt({marker},{image},{10,1,9})),"exact context fit");
        rejected(prepare_image_prompt({marker},{image},{9,1,9}),ImagePromptError::ContextOverflow);
        rejected(prepare_image_prompt({marker},{image},{10,1,8}),ImagePromptError::TokenLimit);
        rejected(prepare_image_prompt({1},{},{0,0,1}),ImagePromptError::InvalidLimits);
        rejected(prepare_image_prompt({1},{},{1,2,1}),ImagePromptError::InvalidLimits);
        rejected(prepare_image_prompt({1},{},{1,0,0}),ImagePromptError::InvalidLimits);
        rejected(prepare_image_prompt({1},{},{2147483648ULL,0,1}),ImagePromptError::InvalidLimits);
        rejected(prepare_image_prompt({1},{},{2147483647,0,2147483647}),ImagePromptError::InvalidLimits);
        rejected(prepare_image_prompt({1},{},{2147483647,2147483647,1}),ImagePromptError::ContextOverflow);
        check(bool(prepare_image_prompt({1},{},{2147483647,2147483646,1})),"wide exact arithmetic");
        rejected(prepare_image_prompt({1},{},{1,std::numeric_limits<uint64_t>::max(),1}),ImagePromptError::InvalidLimits);
        std::cout<<"PASS text, cardinality, source layout residues, ordering, negative contracts, checked context\n";
        return 0;
    } catch (const std::exception & e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
