def validate_grades(grade) :
    return 0 <= grade <= 20

def validate_studytime(studytime):
    return studytime in [1,2,3,4]

def validate_absences(absences):
    return absences >= 0

def validate_failures(failures):
    return failures >= 0

def validate_age(age):
    return 15 <= age <= 22

def get_valid_input(message, data_type, validation_function):
    while True:
        try :
            value = data_type(input(message))
            if validation_function(value):
                return value
            else :
                print("Invalid input! Please try again")
        except ValueError:
            print("Please enter a valid value")