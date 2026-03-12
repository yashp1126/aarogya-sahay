from fastapi import FastAPI, Request, Form,Depends
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, RedirectResponse
from starlette.middleware.sessions import SessionMiddleware
from database import get_db
import hashlib
from pydantic import BaseModel
from rag.rag_engine import simple_rag
import traceback
import joblib
import pandas as pd
from pathlib import Path
from datetime import date
import re



app = FastAPI()
app.add_middleware(SessionMiddleware, secret_key="yashpanchal")


app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")
model_path = Path("ml_models/saved_models/disease_cost_prediction.pkl")

model = joblib.load(model_path)
class PatientData(BaseModel):
    Gender: str
    Blood_Group: str
    Medical_Condition: str
    Admission_Type: str
    Medication: str
    Test_Results: str
    room_type: str
    Age: int
    Length_of_Stay: int
    Smoking: int
    Drinking: int
    Marijuana: int
    Tobacco: int
    Drugs: int

def predict_disease_cost(features: dict):

    df = pd.DataFrame([features])
    prediction = model.predict(df)[0]

    return float(prediction)
@app.post("/predict-cost")
def predict_cost(data:PatientData):
    df = pd.DataFrame([{"Gender": data.Gender,
        "Blood Group": data.Blood_Group,
        "Medical Condition": data.Medical_Condition,
        "Admission Type": data.Admission_Type,
        "Medication": data.Medication,
        "Test Results": data.Test_Results,
        "room_type": data.room_type,
        "Age": data.Age,
        "Length of Stay": data.Length_of_Stay,
        "Smoking": data.Smoking,
        "Drinking": data.Drinking,
        "Marijuana": data.Marijuana,
        "Tobacco": data.Tobacco,
        "Drugs": data.Drugs}])
    
    prediction = model.predict(df)[0]

    return {"Predicted disease cost":round(float(prediction),2)
            }

def extract_info(message:str):
    msg = message.lower()
    data = {
        "Gender": "Male",
        "Blood Group": "B+",
        "Medical Condition": "General",
        "Admission Type": "Emergency",
        "Medication": "Standard",
        "Test Results": "Normal",
        "room_type": "General Ward",
        "Age": 20,
        "Length of Stay": 3,
        "Smoking": 0,
        "Drinking": 0,
        "Marijuana": 0,
        "Tobacco": 0,
        "Drugs": 0
    }
    if "cancer" in msg:
        data["Medical Condition"] = "Cancer"

    elif "covid" in msg or "corona" in msg:
        data["Medical Condition"] = "COVID-19"

    elif "diabetes" in msg or "sugar" in msg:
        data["Medical Condition"] = "Diabetes"

    elif "asthma" in msg or "breathing problem" in msg:
        data["Medical Condition"] = "Asthma"

    elif "hypertension" in msg or "bp" in msg:
        data["Medical Condition"] = "Hypertension"

    elif "migraine" in msg or "headache" in msg:
        data["Medical Condition"] = "Migraine"

    elif "heart" in msg or "chest pain" in msg:
        data["Medical Condition"] = "Heart Disease"

    elif "flu" in msg or "viral" in msg:
        data["Medical Condition"] = "Flu"

    elif "checkup" in msg or "routine" in msg:
        data["Medical Condition"] = "Healthy"

    elif "dengue" in msg:
        data["Medical Condition"] = "Dengue"


    

    if "private room" in msg:
        data["room_type"] = "Private Room"

    elif "icu" in msg:
        data["room_type"] = "ICU"

    elif "general ward" in msg:
        data["room_type"] = "General Ward"


    

    if "5 day" in msg or "5 days" in msg:
        data["Length of Stay"] = 5

    elif "10 day" in msg or "10 days" in msg:
        data["Length of Stay"] = 10
    elif "20 day" in msg or "20 days" in msg:
        data["Length of Stay"] = 20
    elif "30 day" in msg or "30 days" in msg:
        data["Length of Stay"] = 30
    elif "40 day" in msg or "40 days" in msg:
        data["Length of Stay"] = 40
    elif "50 day" in msg or "50 days" in msg:
        data["Length of Stay"] = 50
    elif "60 day" in msg or "60 days" in msg:
        data["Length of Stay"] = 60

    return data

def get_govt_scheme_coverage(db, patient_salary):
    cursor = db.cursor()

    cursor.execute("""
    SELECT max_coverage
    FROM govt_schemes
    WHERE income_limit >= :salary
    ORDER BY income_limit ASC
    FETCH FIRST 1 ROW ONLY
""", {"salary": patient_salary})
    
    result = cursor.fetchone()

    return result[0] if result else 0






@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


def require_role(request: Request, allowed_roles: list):
    role = request.session.get("role")
    if role not in allowed_roles:
        return None
    return role

@app.get("/patient/login",response_class=HTMLResponse)
def patient_login(request :Request):
    return templates.TemplateResponse("patientlogin.html",{"request":request})

@app.get("/patient/dashboard",response_class=HTMLResponse)
def patient_dashboard(request:Request):
    return templates.TemplateResponse("patientdashboard.html",{"request" : request})

def mask_salary(salary: int) -> str:
    salary_str = str(salary)
    return "*" * len(salary_str)

@app.get("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/")


@app.get("/patient/profile", response_class=HTMLResponse)
def patient_profile(request: Request, db=Depends(get_db)):

    print("🔥 PROFILE ROUTE HIT")

    print("SESSION CONTENT:", request.session)

    phone = request.session.get("patient_phone")
    print("PHONE FROM SESSION:", phone)

    if phone is None:
        print("❌ NO PHONE IN SESSION")
        return RedirectResponse("/", status_code=302)

    cursor = db.cursor()

    cursor.execute("""
        SELECT
            patient_id,
            patient_name,
            city,
            State,
            profession,
            Salary,
            blood_group,
            dob,
            address,
            phone_number
        FROM patient_info
        WHERE phone_number = :phone
    """, {"phone": phone})

    row = cursor.fetchone()
    print("DB ROW:", row)

    cursor.close()

    if row is None:
        print("❌ NO PATIENT FOUND")
        return RedirectResponse("/", status_code=302)

    patient = {
        "patient_id": row[0],
        "name": row[1],
        "city": row[2],
        "State":row[3],
        "profession":row[4],
        "Salary":mask_salary(row[5]),
        "blood_group": row[6],
        "dob": row[7].strftime("%d-%m-%Y"),
        "address": row[8],
        "phone": row[9 ]
    }

    print("✅ PATIENT OBJECT:", patient)

    return templates.TemplateResponse(
        "patient_profile.html",
        {
            "request": request,
            "patient": patient
        }
    )


@app.post("/patient/login")
def patient_login(
    request: Request,
    phone: str = Form(...),
    password: str = Form(...),
    db=Depends(get_db)
):
    cursor = db.cursor()

    password_hash = hashlib.sha256(password.encode()).hexdigest()

    cursor.execute("""
        SELECT patient_id
        FROM patient_info
        WHERE phone_number = :phone
          AND password = :pwd
    """, {
        "phone": phone,
        "pwd": password_hash
    })

    user = cursor.fetchone()
    cursor.close()

    if user:
        # ✅ set session AFTER validation
        request.session["patient_phone"] = phone
        request.session["patient_id"] = user[0]
        request.session["role"] = "patient"

        return RedirectResponse(
            "/patient/dashboard",
            status_code=303
        )

    return templates.TemplateResponse(
        "patientlogin.html",
        {
            "request": request,
            "error": "Invalid phone number or password"
        },
        status_code=401
    )




@app.get("/patient/register", response_class=HTMLResponse)
def patient_register(request: Request):
    return templates.TemplateResponse("patientregister.html",{"request":request})


@app.post("/patient/register")
def patient_register(
    fullname: str = Form(...),
    phone: str = Form(...),
    password: str = Form(...),
    confirm_password: str = Form(...),
    city: str = Form(...),
    state: str = Form(...),
    profession: str = Form(...),
    salary: int = Form(...),
    blood_group: str = Form(...),
    dob: str = Form(...),
    address: str = Form(...),
    db = Depends(get_db)
):
    if password != confirm_password:
        return {"error": "Passwords do not match"}

    cursor = db.cursor()

    cursor.execute(
        "SELECT 1 FROM patient_info WHERE phone_number = :phone",
        {"phone": phone}
    )

    if cursor.fetchone():
        cursor.close()
        return {"error": "Patient already registered"}

    import hashlib
    password_hash = hashlib.sha256(password.encode()).hexdigest()

    cursor.execute("""
        INSERT INTO patient_info
        (Patient_name, city, state, profession, salary, blood_group, dob, address, phone_number, password)
        VALUES
        (:name, :city, :state, :profession, :salary, :bg, TO_DATE(:dob, 'YYYY-MM-DD'), :addr, :phone, :pwd)
    """, {
        "name": fullname,
        "city": city,
        "State": state,
        "profession": profession,
        "Salary": salary,
        "bg": blood_group,
        "dob": dob,
        "addr": address,
        "phone": phone,
        "pwd": password_hash
    })

    db.commit()
    cursor.close()

    return RedirectResponse(url="/patient/login", status_code=303)

@app.get("/doctor-staff/dashboard",response_class=HTMLResponse)
def doctorstaffdashboard(request:Request):
    return templates.TemplateResponse("doctorstaffdashboard.html",{"request":request})

@app.get("/doctor-staff/login",response_class=HTMLResponse)
def doctorstafflogin(request:Request):
    return templates.TemplateResponse("doctorstafflogin.html",{"request":request})


@app.post("/doctor-staff/login")
def doctorstaff_login(
    request: Request,
    role: str = Form(...),
    doctorid: int | None = Form(None),
    phone: str = Form(...),
    password: str = Form(...),
    staff_uid: int | None = Form(None),
    db = Depends(get_db)
):
    cursor = db.cursor()
    password_hash = hashlib.sha256(password.encode()).hexdigest()

    try:
        # ================= DOCTOR LOGIN =================
        if role == "doctor":
            if not doctorid:
                return templates.TemplateResponse(
                    "doctorstafflogin.html",
                    {
                        "request": request,
                        "error": "Doctor ID required"
                    },
                    status_code=400
                )

            cursor.execute("""
                SELECT Doctor_id
                FROM doctor_info
                WHERE Doctor_id = :1
                  AND phone_number = :2
                  AND password_hash = :3
            """, (
                doctorid,
                phone,
                password_hash
            ))

            doctor = cursor.fetchone()

            if not doctor:
                return templates.TemplateResponse(
                    "doctorstafflogin.html",
                    {
                        "request": request,
                        "error": "Invalid Doctor credentials"
                    },
                    status_code=401
                )

            request.session["doctorid"] = doctor[0]
            request.session["role"] = "doctor"

            return RedirectResponse("/doctor-staff/dashboard", status_code=303)

        # ================= STAFF LOGIN =================
        elif role == "staff":
            if not staff_uid:
                return templates.TemplateResponse(
                    "doctorstafflogin.html",
                    {
                        "request": request,
                        "error": "Staff UID required"
                    },
                    status_code=400
                )

            cursor.execute("""
                SELECT staff_uid
                FROM staff_info
                WHERE staff_uid = :1
                  AND phone_number = :2
                  AND password_hash = :3
            """, (
                staff_uid,
                phone,
                password_hash
            ))

            staff = cursor.fetchone()

            if not staff:
                return templates.TemplateResponse(
                    "doctorstafflogin.html",
                    {
                        "request": request,
                        "error": "Invalid Staff credentials"
                    },
                    status_code=401
                )

            request.session["staff_uid"] = staff[0]
            request.session["role"] = "staff"

            return RedirectResponse("/doctor-staff/dashboard", status_code=303)

        # ================= INVALID ROLE =================
        return templates.TemplateResponse(
            "doctorstafflogin.html",
            {
                "request": request,
                "error": "Please select a valid role"
            },
            status_code=400
        )

    except Exception as e:
        print("LOGIN DB ERROR:", e)
        return templates.TemplateResponse(
            "doctorstafflogin.html",
            {
                "request": request,
                "error": "Database error"
            },
            status_code=500
        )

    finally:
        cursor.close()





@app.get("/doctor-staff/register", response_class=HTMLResponse)
def doctorstaffregister(request: Request):
    return templates.TemplateResponse("doctorstaffregister.html",{"request":request})

@app.post("/doctor-staff/register")
def doctorstaffregister(
    fullname: str = Form(...),
    phonenumber: str = Form(...),
    doctorid: int | None = Form(None),
    specialisation: str | None = Form(None),
    staff_uid: int | None = Form(None),
    designation: str | None = Form(None),
    password: str = Form(...),
    role: str = Form(...),
    db = Depends(get_db)
):
    cursor = db.cursor()
    password_hash = hashlib.sha256(password.encode()).hexdigest()

    try:
        # ================= DOCTOR =================
        if role == "doctor":
            if not doctorid or not specialisation:
                return {"error": "Doctor ID and specialisation are required"}

            cursor.execute(
                "SELECT 1 FROM doctor_info WHERE Doctor_id = :1",
                (doctorid,)
            )

            if cursor.fetchone():
                return {"error": "Doctor already registered"}

            cursor.execute("""
                INSERT INTO doctor_info
                (Doctor_id, doctor_name, specialisation, phone_number, password_hash)
                VALUES
                (:1, :2, :3, :4, :5)
            """, (
                doctorid,
                fullname,
                specialisation,
                phonenumber,
                password_hash
            ))

        # ================= STAFF =================
        else:
            if not staff_uid or not designation:
                return {"error": "Staff UID and Designation required"}

            cursor.execute(
                "SELECT 1 FROM staff_info WHERE staff_uid = :1",
                (staff_uid,)
            )

            if cursor.fetchone():
                return {"error": "Staff already registered"}

            cursor.execute("""
                INSERT INTO staff_info
                (staff_uid, staff_name, designation, phone_number, password_hash)
                VALUES
                (:1, :2, :3, :4, :5)
            """, (
                staff_uid,
                fullname,
                designation,
                phonenumber,
                password_hash
            ))

        db.commit()
        return RedirectResponse("/doctor-staff/login", status_code=303)

    except Exception as e:
        db.rollback()
        print("DB ERROR:", e)
        return {"error": "Database error"}

    finally:
        cursor.close()

@app.get("/patient/chatbot", response_class=HTMLResponse)
def chatbot_page(request: Request):
    return templates.TemplateResponse("chatbot.html", {"request": request})


@app.get("/doctor-staff/chatbot", response_class=HTMLResponse)
def staff_chatbot_page(request: Request):
    return templates.TemplateResponse("staff_chatbot.html", {"request": request})    

class ChatRequest(BaseModel):
    message: str
    session_id: int

def normalize_state(state: str):
    state = state.strip().lower()

    mapping = {
        "maharashtra": "MH",
        "mh": "MH",
        "tamil nadu": "TN",
        "tn": "TN",
        "gujarat": "GJ",
        "gj": "GJ",
        "telangana": "TS",
        "ts": "TS",
        "andhra pradesh": "AP",
        "ap": "AP",
        "kerala": "KL",
        "kl": "KL",
        "west bengal": "WB",
        "wb": "WB",
        "karnataka": "KA",
        "ka": "KA",
        "odisha": "OD",
        "od": "OD",
        "rajasthan": "RJ",
        "rj": "RJ"
    }

    return mapping.get(state, state.upper())



def store_treatment_prediction(db, patient_id, disease, predicted_cost):

    try:
        cursor = db.cursor()

        cursor.execute("""
            INSERT INTO treatment_predictions
            (prediction_id, patient_id, disease, predicted_cost, predicted_on, model_version)
            VALUES
            (prediction_seq.NEXTVAL, :pid, :disease, :cost, SYSDATE, 'v1')
        """, {
            "pid": patient_id,
            "disease": disease,
            "cost": float(predicted_cost)
        })


        print("Patient ID:", patient_id)
        print("Disease:", disease)
        print("Predicted cost:", predicted_cost)
        db.commit()
        cursor.close()

    except Exception as e:
        db.rollback()
        print("❌ ERROR inserting prediction:", e)


def save_assistant_message(db, session_id, message):
    cursor = db.cursor()

    cursor.execute("""
    INSERT INTO chat_messages
    (message_id, session_id, sender, message_text)
    VALUES
    (chat_message_seq.NEXTVAL, :sid, 'assistant', :msg)
    """, {
        "sid": session_id,
        "msg": message
    })

    db.commit()
    cursor.close()  

@app.post("/chat/patient")
async def chat(request: Request, req: ChatRequest, db=Depends(get_db)):

    role = require_role(request, ["patient"])
    if not role:
        return {"response": "Unauthorized access"}

    try:
        patient_id = request.session.get("patient_id")
        if not patient_id:
            return {"response": "Session expired. Please login again."}

        cursor = db.cursor()

        # Save user message
        cursor.execute("""
        INSERT INTO chat_messages
        (message_id, session_id, sender, message_text)
        VALUES
        (chat_message_seq.NEXTVAL, :sid, 'user', :msg)
        """, {
            "sid": req.session_id,
            "msg": req.message
        })

        db.commit()

        cursor.execute("""
            SELECT Patient_name, city, State, profession, Salary, DOB
            FROM patient_info
            WHERE patient_id = :pid
        """, {"pid": patient_id})

        patient = cursor.fetchone()
        if not patient:
            return {"response": "Patient profile not found."}

        name = patient[0]
        state = normalize_state(patient[2])
        salary = patient[4]
        dob = patient[5]

        msg = req.message.lower()
        today = date.today()
        age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))

        # ---------- GREETING ----------
        if msg in ["hi", "hello", "hey"]:
            response = f"Hello {name}, please tell me your treatment details so I can help you."
            save_assistant_message(db, req.session_id, response)
            return {"response": response}

        # ---------- EXIT ----------
        if any(x in msg for x in ["thank you", "thanks", "bye"]):
            response = "Stay safe and healthy. Goodbye."
            save_assistant_message(db, req.session_id, response)
            return {"response": response}

        user_says_no_insurance = any(x in msg for x in [
            "no insurance",
            "don't have insurance",
            "do not have insurance",
            "no policy"
        ])

        user_wants_insurance = any(x in msg for x in [
            "insurance claim",
            "use insurance",
            "check insurance",
            "insurance coverage",
            "my policy",
            "policy id"
        ])

        # =========================================================
        # ---------- MEDICAL DETECTION ----------
        # =========================================================
        medical_keywords = [
            "suffered", "admitted", "hospital", "treatment",
            "medication", "disease", "diagnosed", "surgery",
            "cancer","covid","diabetes","asthma",
            "hypertension","migraine","heart","flu","dengue"
        ]

        if any(x in msg for x in medical_keywords):

            features = extract_info(req.message)
            disease = features.get("Medical Condition", "UNKNOWN")
            predicted_cost = predict_disease_cost(features)

            store_treatment_prediction(db, patient_id, disease, predicted_cost)
            db.commit()

            # ---------- INSURANCE ----------
            if not user_says_no_insurance and user_wants_insurance:

                cursor.execute("""
                    SELECT patient_policy_id, policy_id, remaining_sum_insured
                    FROM patient_purchased_policy
                    WHERE patient_id = :pid
                    AND end_date >= SYSDATE
                """, {"pid": patient_id})

                insurance = cursor.fetchone()

                if insurance:
                    patient_policy_id = insurance[0]
                    policy_id = insurance[1]
                    remaining_sum_insured = insurance[2]

                    cursor.execute("""
                        SELECT co_payment_percent
                        FROM insurance_policy_master
                        WHERE policy_id = :pid
                    """, {"pid": policy_id})

                    policy_data = cursor.fetchone()
                    co_payment = policy_data[0]

                    insurance_coverable = min(predicted_cost, remaining_sum_insured)
                    patient_share = (insurance_coverable * co_payment) / 100
                    insurance_pay = insurance_coverable - patient_share

                    out_of_pocket = predicted_cost - insurance_pay
                    new_remaining = max(0, remaining_sum_insured - insurance_pay)

                    cursor.execute("""
                        UPDATE patient_purchased_policy
                        SET remaining_sum_insured = :new_val
                        WHERE patient_policy_id = :ppid
                    """, {
                        "new_val": new_remaining,
                        "ppid": patient_policy_id
                    })

                    cursor.execute("""
                        INSERT INTO claim_history
                        (claim_id, patient_policy_id, claim_amount, claim_date, hospital_name)
                        VALUES
                        (claim_seq.NEXTVAL, :ppid, :amount, SYSDATE, :hospital)
                    """, {
                        "ppid": patient_policy_id,
                        "amount": insurance_pay,
                        "hospital": "AI Hospital System"
                    })

                    db.commit()

                    response = (
                        f"{name}, your predicted treatment cost is ₹{predicted_cost:.2f}.\n"
                        f"Insurance policy ID: {policy_id}\n"
                        f"Insurance paid: ₹{insurance_pay:.2f}\n"
                        f"Your co-payment: ₹{patient_share:.2f}\n"
                        f"Remaining coverage: ₹{new_remaining:.2f}\n"
                        f"Final out-of-pocket expense: ₹{out_of_pocket:.2f}"
                    )

                    save_assistant_message(db, req.session_id, response)
                    return {"response": response}

            # ---------- GOVERNMENT SCHEME ----------
            scheme = get_govt_scheme_details(db, salary, age, state, disease)

            if scheme:
                govt_cover = scheme["coverage"]
                scheme_name = scheme["name"]
                coverage_type = scheme["coverage_type"]
                insurance_type = scheme["insurance_type"]
            else:
                govt_cover = 0
                scheme_name = None

            out_of_pocket = max(0, predicted_cost - govt_cover)

            if scheme_name:

                if predicted_cost > govt_cover:
                    response = (
                        f"{name}, your predicted treatment cost is ₹{predicted_cost:.2f}.\n"
                        f"You are eligible for government scheme: {scheme_name}.\n"
                        f"Coverage amount: ₹{govt_cover:.2f} ({coverage_type}).\n"
                        f"Insurance type: {insurance_type}.\n"
                        f"You need to pay ₹{out_of_pocket:.2f}."
                    )
                else:
                    response = (
                        f"{name}, good news!\n"
                        f"You are eligible for government scheme: {scheme_name}.\n"
                        f"Treatment cost ₹{predicted_cost:.2f} fully covered.\n"
                        f"You pay nothing."
                    )

                save_assistant_message(db, req.session_id, response)
                return {"response": response}

            response = (
                f"{name}, your predicted treatment cost is ₹{predicted_cost:.2f}.\n"
                f"No insurance or government scheme applied.\n"
                f"You need to pay full amount."
            )

            save_assistant_message(db, req.session_id, response)
            return {"response": response}

        # =========================================================
        # ---------- FALLBACK ----------
        # =========================================================
        patient_context = f"""
        Name: {name}
        State: {state}
        Salary: {salary}
        """

        answer = simple_rag(req.message, patient_context)

        save_assistant_message(db, req.session_id, answer)

        return {"response": answer}

    except Exception as e:
        traceback.print_exc()
        return {"response": str(e)}


@app.post("/chat/new")
async def create_new_chat(request: Request, db=Depends(get_db)):

    patient_id = request.session.get("patient_id")

    if not patient_id:
        return {"error": "Session expired"}

    cursor = db.cursor()

    cursor.execute("""
        INSERT INTO chat_sessions
        (session_id, patient_id, title)
        VALUES
        (chat_session_seq.NEXTVAL, :pid, 'New Chat')
    """, {"pid": patient_id})

    db.commit()

    cursor.execute("SELECT chat_session_seq.CURRVAL FROM dual")
    session_id = cursor.fetchone()[0]

    cursor.close()

    return {"session_id": session_id}


@app.get("/chat/history/{session_id}")
async def chat_history(session_id: int, db=Depends(get_db)):

    try:
        cursor = db.cursor()

        cursor.execute("""
            SELECT sender, message
            FROM chat_messages
            WHERE session_id = :sid
            ORDER BY message_id
        """, {"sid": session_id})

        rows = cursor.fetchall()

        messages = []

        for r in rows:
            messages.append({
                "sender": r[0],
                "message": r[1]
            })

        cursor.close()

        return {"messages": messages}

    except Exception as e:
        print("CHAT HISTORY ERROR:", e)
        return {"messages": []}

@app.delete("/chat/delete/{session_id}")
async def delete_chat(session_id: int, db=Depends(get_db)):
    try:
        cursor = db.cursor()

        # delete messages first
        cursor.execute("""
        DELETE FROM chat_messages
        WHERE session_id = :sid
        """, {"sid": session_id})

        # delete session
        cursor.execute("""
        DELETE FROM chat_sessions
        WHERE session_id = :sid
        """, {"sid": session_id})

        db.commit()
        cursor.close()

        return {"status": "deleted"}

    except Exception as e:
        return {"error": str(e)}

def map_disease_to_scheme_category(disease: str):
    d = disease.strip().upper()
    if d in ["Pregnancy"]:
        return "MATERNITY"
    
    if d in ["CANCER", "HEART DISEASE", "KIDNEY FAILURE"]:
        return "CRITICAL"

    if d in ["COVID-19", "FLU", "DENGUE"]:
        return "ALL_MAJOR"

    if d in ["DIABETES", "HYPERTENSION", "ASTHMA"]:
        return "ALL"

    return "ALL"


def get_govt_scheme_details(db, salary, age, state, disease):

    state = normalize_state(state)
    disease_category = map_disease_to_scheme_category(disease)

    cursor = db.cursor()

    cursor.execute("""
    SELECT scheme_name,
           max_coverage,
           coverage_type,
           insurance_type,
           disease_category,
           hospital_required,

           CASE
               WHEN UPPER(disease_category) = :category
                    AND UPPER(applicable_state) = :state THEN 1

               WHEN UPPER(disease_category) = :category
                    AND UPPER(applicable_state) = 'INDIA' THEN 2

               WHEN UPPER(disease_category) = 'ALL_MAJOR'
                    AND UPPER(applicable_state) = :state THEN 3

               WHEN UPPER(disease_category) = 'ALL_MAJOR'
                    AND UPPER(applicable_state) = 'INDIA' THEN 4

               WHEN UPPER(disease_category) = 'ALL' THEN 5
               ELSE 99
           END AS priority

    FROM govt_schemes

    WHERE :salary <= NVL(income_limit, 999999999)
    AND :age BETWEEN min_age AND max_age
    AND (
            UPPER(applicable_state) = :state
         OR UPPER(applicable_state) = 'INDIA'
        )
    AND (
            UPPER(disease_category) = :category
         OR UPPER(disease_category) = 'ALL_MAJOR'
         OR UPPER(disease_category) = 'ALL'
        )

    ORDER BY priority ASC, max_coverage DESC
    FETCH FIRST 1 ROW ONLY
    """, {
        "salary": salary,
        "age": age,
        "state": state,
        "category": disease_category
    })

    row = cursor.fetchone()

    if row:
        print("DEBUG → Selected scheme:", row[0], "Category:", disease_category)
        return format_scheme(row)

    print("DEBUG → No scheme matched")
    return None
def format_scheme(row):
    return {
        "name": row[0],
        "coverage": row[1],
        "coverage_type": row[2],
        "insurance_type": row[3],
        "disease_category": row[4],
        "hospital_required": row[5]
    }



def get_patient_profile(db, patient_id):

    cursor = db.cursor()

    cursor.execute("""
        SELECT patient_name, blood_group, phone_number, address, dob
        FROM patient_info
        WHERE patient_id = :pid
    """, {"pid": patient_id})

    row = cursor.fetchone()

    if not row:
        return "Patient not found."

    dob = row[4]
    today = date.today()
    age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))

    return f"""
Patient Profile
Name: {row[0]}
Age: {age}
Blood Group: {row[1]}
Contact: {row[2]}
Address: {row[3]}
"""



def get_disease_history(db, patient_id):

    cursor = db.cursor()

    cursor.execute("""
        SELECT disease_name, diagnosis_date, status, treatment_given
        FROM disease_history
        WHERE patient_id = :pid
        ORDER BY diagnosis_date DESC
    """, {"pid": patient_id})

    rows = cursor.fetchall()

    if not rows:
        return "No disease history available."

    result = "Disease History:\n"

    for r in rows:
        result += f"""
Disease: {r[0]}
Diagnosed: {r[1]}
Status: {r[2]}
Treatment: {r[3]}
-------------------
"""
    return result



def get_predicted_cost(db, patient_id):

    cursor = db.cursor()

    cursor.execute("""
        SELECT disease, predicted_cost, predicted_on
        FROM treatment_predictions
        WHERE patient_id = :pid
        ORDER BY predicted_on DESC
        FETCH FIRST 1 ROW ONLY
    """, {"pid": patient_id})

    row = cursor.fetchone()

    if not row:
        return "No predicted treatment cost available."

    return f"""
Latest AI Cost Prediction
Disease: {row[0]}
Predicted Cost: ₹{row[1]:,.2f}
Predicted On: {row[2]}
"""



def get_total_admitted_patients(db):

    cursor = db.cursor()

    cursor.execute("""
        SELECT COUNT(*)
        FROM admissions
        WHERE status = 'ADMITTED'
    """)

    count = cursor.fetchone()[0]

    return f"Total patients currently admitted: {count}"

def extract_patient_id(message: str):
    """
    Extract patient ID from chatbot message.
    Accepts formats like:
    - patient 101
    - patient id 101
    - id 101
    """

    match = re.search(r'(patient\s*id\s*|patient\s*|id\s*)(\d+)', message.lower())

    if match:
        return int(match.group(2))

    return None

@app.post("/chat/staff")
async def chat_staff(request: Request, req: ChatRequest, db=Depends(get_db)):

    role = require_role(request, ["doctor", "staff"])
    if not role:
        return {"response": "Unauthorized access"}

    try:
        cursor = db.cursor()

        # Save user message
        cursor.execute("""
        INSERT INTO chat_messages
        (message_id, session_id, sender, message_text)
        VALUES
        (chat_message_seq.NEXTVAL, :sid, 'user', :msg)
        """, {
            "sid": req.session_id,
            "msg": req.message
        })

        response = staff_chatbot_engine(db, req.message, role)

        response_text = response["response"]

        # Save assistant message
        cursor.execute("""
        INSERT INTO chat_messages
        (message_id, session_id, sender, message_text)
        VALUES
        (chat_message_seq.NEXTVAL, :sid, 'assistant', :msg)
        """, {
            "sid": req.session_id,
            "msg": response_text
        })

        db.commit()
        cursor.close()

        return {"response": response_text}

    except Exception as e:
        traceback.print_exc()
        return {"response": "Error processing request"}


def get_patient_data(db,patient_id):
    cursor = db.cursor()

    cursor.execute("""select Patient_name, city, State, from patient_info where patient_id =:pid""",{"pid": patient_id})


from datetime import date

def get_full_patient_record(db, patient_id):

    cursor = db.cursor()

    # ---------------- PATIENT INFO ----------------
    cursor.execute("""
        SELECT patient_name, city, state, profession,
               salary, blood_group, dob, address, phone_number
        FROM patient_info
        WHERE patient_id = :pid
    """, {"pid": patient_id})

    patient = cursor.fetchone()

    if not patient:
        return "❌ Patient not found."

    # ---------------- MEDICAL HISTORY ----------------
    cursor.execute("""
        SELECT appointment_date, treatment_cost, disease_desc, chronic_flag
        FROM disease_history
        WHERE patient_id = :pid
        ORDER BY appointment_date DESC
    """, {"pid": patient_id})

    history = cursor.fetchall()
    cursor.close()

    # ---------------- FORMATTED OUTPUT ----------------
    response = f"""
━━━━━━━━━━━━━━━━━━━━━━
🧾 PATIENT PROFILE
━━━━━━━━━━━━━━━━━━━━━━
👤 Name        : {patient[0]}
📍 City        : {patient[1]}
🗺 State       : {patient[2]}
💼 Profession  : {patient[3]}
🩸 Blood Group : {patient[5]}
📞 Contact     : {patient[8]}
🏠 Address     : {patient[7]}

━━━━━━━━━━━━━━━━━━━━━━
🏥 MEDICAL HISTORY
━━━━━━━━━━━━━━━━━━━━━━
"""

    if not history:
        response += "No medical history available.\n"
    else:
        for idx, record in enumerate(history, start=1):
            response += f"""
Record {idx}
------------
📅 Appointment Date : {record[0]}
💰 Treatment Cost   : ₹{record[1]}
🦠 Disease          : {record[2]}
⚠ Chronic           : {record[3]}
"""

    return response


def staff_chatbot_engine(db, message, role):

    msg = message.lower().strip()
    patient_id = extract_patient_id(message)

    # -------- GREETING --------
    if any(x in msg for x in ["hi", "hello", "good morning", "hey"]):
        if role == "doctor":
            return {"response": "Hello Doctor 👋 How can I assist you today?"}
        else:
            return {"response": "Hello Staff 👋 How can I help you today?"}
        
    if "okay thank you bye" in msg or "thanks goodbye" in msg or "okay bye" in msg:
        return{"response":(f"Welcome {role}! it was pleasure i could ease your workflow, feel free to ask me anything anytime.Bye")}

    # -------- HOSPITAL LOAD --------
    if "total admitted" in msg or "hospital load" in msg:
        return {"response": get_total_admitted_patients(db)}

    # -------- PATIENT REQUIRED --------
    if any(x in msg for x in ["profile", "history", "record"]):
        if not patient_id:
            return {"response": "Please provide patient ID. Example: show record of patient 101"}

        return {"response": get_full_patient_record(db, patient_id)}
    
    

    # -------- PATIENT DATA --------
    if "profile" in msg:
        return {"response": get_patient_profile(db, patient_id)}

    elif "history" in msg:
        return {"response": get_disease_history(db, patient_id)}

    elif "predicted cost" in msg or "ai cost" in msg:
        return {"response": get_predicted_cost(db, patient_id)}

    # -------- DEFAULT --------
    return {
        "response": """I can help with:
• Patient profile
• Disease history
• AI predicted cost
• Hospital admitted count

Example:
show profile of patient 101"""
    }


@app.get("/chat/sessions")
async def get_sessions(request: Request, db=Depends(get_db)):

    patient_id = request.session.get("patient_id")

    if not patient_id:
        return {"sessions": []}

    cursor = db.cursor()

    cursor.execute("""
        SELECT session_id, title
        FROM chat_sessions
        WHERE patient_id = :pid
        ORDER BY session_id DESC
    """, {"pid": patient_id})

    rows = cursor.fetchall()

    sessions = []

    for r in rows:
        sessions.append({
            "session_id": r[0],
            "title": r[1]
        })

    cursor.close()

    return {"sessions": sessions}