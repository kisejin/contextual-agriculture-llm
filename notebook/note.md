# Management task - Column
Export to JSON
{
    "context__q_with_context": {
        "accuracy": 3,
        "relevance": 3,
        "completeness": 3,
        "parsimony": 3,
        "avg": this value = 2 * accuracy + relevance + completeness + parsimony
    },
    "nocontext__q_with_context": "...",
    "nocontext__q_without_context": "...",
}

# Identiìy task - Column
* This task is checking the accuracy in generated_answer {"intent":"disease_control","crop_type":{"name":"lua","common_name_vi":"lúa","variety_or_season":"dong_xuan"},"region":{"macro_region":"mien_bac","agro_ecological_context":"dong_bang"},"problem":{"category":"abiotic_stress","name":"rét hại trong giai đoạn đầu cấy lúa"},"answer":"Ngay hôm nay, hãy kiểm tra mạ non có bị héo vàng không. Nếu có, cần phun thuốc chống rét hại (ví dụ: thuốc bảo vệ thực vật chống rét) và giữ nước ấm để tránh rét đậm gây tổn thương. Theo dõi tình trạng mỗi ngày, nếu lá cuộn lại nghiêm trọng, cần xử lý sớm bằng cách phun thuốc điều trị bệnh nấm hoặc vi khuẩn."} identify correct element in gold_answer
    * correct_structure: 1 if the generated_answer is a valid dictionary, 0 otherwise
    * accuracy of key_action: compare the answer in dictionary with key_action column of this row. This value in range of [0, 1]. Higher value mean the action mention in answer is more accurate and same action in key_action column.
    * accuracy of time_frame: compare the answer in dictionary with time_frame column of this row. This value in range of [0, 1]. Higher value mean the time frame mention in answer is more accurate and same time frame in time_frame column.
    * accuracy of plant name: this criteria to check name of crop_type in generated_answer is the same as name plant mention in topic column. So 1 if the name of crop_type in generated_answer is the same as name plant mention in topic column, 0 otherwise.
    * accuracy of intent: compare the intent in generated_answer with intent column of this row. This value in range of [0, 1]. Higher value mean the intent mention in answer is more accurate and same intent in intent column.
    * accuracy of region: compare the macro_region in region object in generated_answer with region column of this row. This value in range of [0, 1]. Higher value mean the region mention in answer is more accurate and same region in region column.
    * accuracy of season: compare the variety_or_season in crop_type object in generated_answer with season column of this row. This value in range of [0, 1]. Higher value mean the season mention in answer is more accurate and same season in season column.
    * accuracy of problem: compare the category in problem object in generated_answer with the q_with_context or q_without_context column of this row. This value in range of [0, 1]. Higher value mean the problem mention in answer is more accurate and explain the problem behind the query of q_with_context or q_without_context column.
Export to JSON
{
    "context__q_with_context": {
        "correct_structure": 1,
        "acc_intent": 0.8,
        "acc_region": 0.9,
        "acc_season": 0.7,
        "acc_problem": 0.6,
        "acc_plant_name": 0.5,
        "acc_key_action": 0.4,
        "acc_time_frame": 0.3,
        "avg": (correct_structure + 2 * acc_intent + acc_region + 2 * acc_season + acc_problem + 2 * acc_plant_name + 2 * acc_key_action + 2 * acc_time_frame) / 13
    },
    "nocontext__q_with_context": "...",
    "nocontext__q_without_context": "...",
}